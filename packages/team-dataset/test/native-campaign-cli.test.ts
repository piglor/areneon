// The campaign's shard and ledger commands: the shard loop (resumable only within its own corpus and shard, torn lines cut), the ledger
// from shards held to the corpus, the code checks (fork HEAD, build record, judged backends), the usage errors, and the real command
// against the built module where it is given.
import { appendFileSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, loadEngine, PINNED_NINJASK_COMMIT, recordHash, showdownBattleBackend } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { freshSpec, loadInteractionClasses, poolHash, traceOf } from "../src/differential-battle.ts";
import { AUDIT_FILES, type CampaignBattle, CampaignError, campaignSeed, type CampaignSource, shownSpeciesHash, targetedCorpus, UNPLAYABLE_ENGINE_ERROR } from "../src/native-campaign.ts";
import { shownSpecies } from "../../public-state/src/index.ts";
import { assertBuildRecord, assertForkCheckout, assertJudged, campaignHost, CampaignUsageError, NATIVE_THREADS_DEFAULT, readShard, runCampaign, runShard } from "../src/native-campaign-cli.ts";
import { ledgerSourcesHash } from "../src/native-campaign-made-with.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR, loadFixtureInputs, readFixtureRun, recordedPilot, regenerate, writeFixtures } from "../src/fixtures.ts";
import { armPool, parsePoolSpec, PoolSpecError } from "../src/native-engine-arm-cli.ts";
import { commitFork } from "./support/fork-repo.ts";

const FORMAT = ACTIVE_FORMAT;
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
  return { dir, commit: commitFork(dir) };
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
    expect((readShard(out) as CampaignBattle[]).every((b) => b.difference === null && b.steps > 2 && b.ms.record === 1 && b.source.fork_commit === COMMIT)).toBe(true);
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
  it("with a first battle (an extension of a corpus) plays only the battles from there, and refuses a line below it", async () => {
    const out = join(tmp(), "ext.jsonl");
    expect(await runShard(ports(), [1, 2], 8, out, 4)).toBe(2);
    expect(readShard(out).map((b) => b.index)).toEqual([5, 7]);
    expect(await runShard(ports(), [1, 2], 8, out, 4)).toBe(0);
    const whole = join(tmp(), "whole.jsonl");
    await runShard(ports(), [1, 2], 8, whole);
    await expect(runShard(ports(), [1, 2], 8, whole, 4)).rejects.toThrow("below the first battle 4");
    await expect(runShard(ports(), [1, 2], 8, out, 9)).rejects.toThrow("first battle");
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
  it("extends a corpus: the old lines and a shard from the first added battle make one ledger, and a gap or a repeated battle is refused", async () => {
    const d = tmp();
    const common = ["--fork-commit", COMMIT, "--max-turns", "30"];
    await runCampaign(["shard", ...common, "--shard", "0/1", "--battles", "3", "--out", join(d, "old.jsonl")], ROOT, undefined, seams);
    const added = (await runCampaign(["shard", ...common, "--shard", "0/1", "--battles", "5", "--from", "3", "--out", join(d, "new.jsonl")], ROOT, undefined, seams)) as { written: number };
    expect(added.written).toBe(2);
    expect(readShard(join(d, "new.jsonl")).map((b) => b.index)).toEqual([3, 4]);
    const ledger = (shards: string[]) => ["ledger", ...common, "--shards", shards.map((f) => join(d, f)).join(","), "--battles", "5", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", FORK.dir];
    await runCampaign(ledger(["old.jsonl", "new.jsonl"]), ROOT, undefined, seams);
    await expect(runCampaign(ledger(["new.jsonl"]), ROOT, undefined, seams)).rejects.toThrow("without a gap");
    await expect(runCampaign(ledger(["old.jsonl", "new.jsonl", "old.jsonl"]), ROOT, undefined, seams)).rejects.toThrow("without a gap");
    await expect(runCampaign(["shard", ...common, "--shard", "0/1", "--battles", "5", "--from", "x", "--out", join(d, "z.jsonl")], ROOT, undefined, seams)).rejects.toThrow(CampaignUsageError);
  }, 600_000);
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

describe("the targeted battles of a campaign", () => {
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  const seams = { native: stand as never, regression_limit: 1, targeted_limit: 2 };
  const run = (...argv: string[]): Promise<unknown> => runCampaign(argv, ROOT, undefined, seams);
  const common = ["--fork-commit", COMMIT, "--max-turns", "15"];
  const CAP = "80";
  const d = tmp();
  const [fresh, one, two] = [join(d, "s.jsonl"), join(d, "t0.jsonl"), join(d, "t1.jsonl")];
  const targeted = `${one},${two}`;
  const linesOf = (): CampaignBattle[] => [one, two].flatMap((f) => readShard(f) as CampaignBattle[]);
  beforeAll(async () => {
    await run("shard", ...common, "--shard", "0/1", "--battles", "2", "--out", fresh);
    await run("shard", "--targeted", ...common, "--shard", "0/2", "--battles", CAP, "--out", one);
    await run("shard", "--targeted", ...common, "--shard", "1/2", "--battles", CAP, "--out", two);
  }, 300_000);

  it("are a corpus of their own: each line names the list and says what it reached, and the fresh lines are as they were", () => {
    const lines = linesOf();
    // Each shard plays its combination (every second battle) until the fifth that reached it, and no further.
    for (const [at, file] of [one, two].entries()) {
      const own = readShard(file) as CampaignBattle[];
      expect(own.map((b) => b.battle_id)).toEqual(own.map((_, k) => `targeted/${at + 2 * k}`));
      expect(own.filter((b) => b.targeted?.reached)).toHaveLength(5);
      expect(own.at(-1)?.targeted?.reached).toBe(true);
    }
    for (const b of lines) {
      expect(b.source.targeted).toEqual({ format: "targeted-battles/6", list_sha256: expect.stringMatching(/^[0-9a-f]{64}$/) });
      expect(b.targeted).toEqual({ reached: expect.any(Boolean), fired: expect.any(Boolean) });
    }
    for (const b of readShard(fresh)) expect(Object.keys(b.source)).not.toContain("targeted");
  });

  it("a shard goes on where it stopped, with the same battles", async () => {
    const cut = join(d, "cut.jsonl");
    const text = readFileSync(one, "utf8");
    writeFileSync(cut, `${text.split("\n").slice(0, 3).join("\n")}\n`);
    const shard = (out: string, k = "0/2", ...more: string[]) => run("shard", "--targeted", ...common, "--shard", k, "--battles", CAP, "--out", out, ...more);
    await shard(cut);
    const seeds = (file: string) => (readShard(file) as CampaignBattle[]).map((b) => [b.index, b.seed, b.targeted]);
    expect(seeds(cut)).toEqual(seeds(one));
    expect(await shard(cut)).toEqual({ written: 0 });
    await expect(shard(cut, "1/2")).rejects.toThrow("not of shard 1/2");
    await expect(shard(cut, "0/2", "--from", "2")).rejects.toThrow("start at the first one");
  }, 300_000);

  it("coverage reports them alone, per combination", async () => {
    const summary = (await run("coverage", ...common, "--shards", targeted, "--battles", CAP, "--out", join(d, "c.json"))) as { battles: number; differences: number; combinations: number };
    expect([summary.battles, summary.differences]).toEqual([linesOf().length, 0]);
    const { coverage } = JSON.parse(readFileSync(join(d, "c.json"), "utf8")) as { coverage: { rows: [string, number, number, number][] } };
    expect(coverage.rows).toHaveLength(summary.combinations);
    expect(coverage.rows.reduce((n, r) => n + r[1], 0)).toBe(linesOf().length);
  }, 120_000);

  it("the ledger takes them as regression battles, and its fresh corpus is the same with and without them", async () => {
    const ledger = (name: string, ...more: string[]): Promise<unknown> => run("ledger", ...common, "--shards", fresh, "--battles", "2", "--out", join(d, `${name}.jsonl`), "--report", join(d, `${name}.json`), "--fork-dir", FORK.dir, ...more);
    await ledger("without");
    await ledger("with", "--targeted-shards", targeted, "--targeted-battles", CAP);
    const read = (name: string) => readAdmissionLines(readFileSync(join(d, `${name}.jsonl`), "utf8"), { showdown_commit: engine.commit });
    const [without, withThem] = [read("without"), read("with")];
    expect(withThem.corpora.map((c) => [c.id.startsWith("regression-targeted"), c.kind, c.battles])).toEqual(expect.arrayContaining([[true, "regression", linesOf().length]]));
    expect(withThem.corpora.find((c) => c.kind === "fresh")).toEqual(without.corpora[0]);
    const report = JSON.parse(readFileSync(join(d, "with.json"), "utf8")) as { targeted: { battles: number } };
    expect(report.targeted.battles).toBe(linesOf().length);
    expect((JSON.parse(readFileSync(join(d, "without.json"), "utf8")) as { targeted: null }).targeted).toBeNull();
    await expect(ledger("gap", "--targeted-shards", one, "--targeted-battles", CAP)).rejects.toThrow("1 of 2 combinations are not played to their end");
    // Three battles hold both combinations, but not five times each.
    const few = join(d, "few.jsonl");
    writeFileSync(few, `${linesOf().filter((b) => b.index < 3).map((b) => JSON.stringify(b)).join("\n")}\n`);
    await expect(ledger("few", "--targeted-shards", few, "--targeted-battles", "3")).rejects.toThrow("at least 10 are needed");
    await expect(ledger("half", "--targeted-shards", targeted)).rejects.toThrow("go together");
    await expect(ledger("fresh", "--targeted-shards", fresh, "--targeted-battles", "2")).rejects.toThrow("at least 10 are needed");
  }, 300_000);

  it("a scripted corpus that could admit gets no ledger without them, and they go with no pair", async () => {
    await expect(run("ledger", ...common, "--shards", fresh, "--battles", "20000", "--out", join(d, "x"), "--report", join(d, "y"), "--fork-dir", FORK.dir)).rejects.toThrow("needs the campaign's targeted battles");
    await expect(run("ledger", "--targeted", ...common, "--shards", fresh, "--battles", "2", "--out", join(d, "x"), "--report", join(d, "y"))).rejects.toThrow("--targeted goes with");
    await expect(run("coverage", ...common, "--battles", "2", "--out", join(d, "x"))).rejects.toThrow("coverage needs --shards");
  }, 120_000);

  it("a line that does not say what it reached is refused, and an unplayable one is left out only when it was recorded again", () => {
    const lines = linesOf().slice(0, 3);
    const base = { fork_commit: COMMIT, pool_hash: "a".repeat(64), list_sha256: "b".repeat(64), reasons_sha256: "c".repeat(64), classes: loadInteractionClasses(), verify: () => undefined, verifyUnplayable: () => undefined };
    const source = (lines[0] as CampaignBattle).source;
    const dead = (index: number) => ({ source, index, unplayable: { phase: "record" as const, engine_error: UNPLAYABLE_ENGINE_ERROR as typeof UNPLAYABLE_ENGINE_ERROR } });
    expect(targetedCorpus({ ...base, lines: [dead(0), ...lines.slice(1)] }).corpus.battles).toBe(2);
    expect(() => targetedCorpus({ ...base, lines: [dead(0), dead(1), dead(2)] })).toThrow("no compared battle");
    const { targeted: _said, ...silent } = lines[0] as CampaignBattle;
    expect(() => targetedCorpus({ ...base, lines: [silent as CampaignBattle, ...lines.slice(1)] })).toThrow("does not say whether it reached");
  });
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
    [[], "campaign: shard | ledger | coverage | check | refusals | host"],
    [["bogus"], "campaign: shard | ledger | coverage | check | refusals | host"],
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
  // A second, distinct dataset: the committed fixture's sizes and pilot under other keys.
  const scratch = mkdtempSync(join(tmpdir(), "campaign-pool-"));
  const inputs = loadFixtureInputs(engine, FORMAT);
  const SECOND = join(scratch, "second");
  writeFixtures(SECOND, regenerate(inputs, { ...readFixtureRun(fixtures), dataset_id: "pool-v1", generation_key: "11".repeat(32), assignment_key: "22".repeat(32) }, recordedPilot(inputs, fixtures)));
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  const seams = { native: stand as never, regression_limit: 1 };
  const base = ["--fork-commit", COMMIT, "--max-turns", "30"];
  type Report = { pool: { kind: string; pool_hash: string; dataset_hash: string; teams: number; excluded_teams: number; excluded_abilities: string[] } };
  const ledgerOf = async (d: string, extra: string[]): Promise<Report> => {
    await runCampaign(["shard", ...base, ...extra, "--shard", "0/1", "--battles", "2", "--out", join(d, "s.jsonl")], ROOT, undefined, seams);
    return (await runCampaign(["ledger", ...base, ...extra, "--shards", join(d, "s.jsonl"), "--battles", "2", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", FORK.dir], ROOT, undefined, seams)) as Report;
  };

  it("reads --pool as the committed fixtures or a verified dataset directory, and refuses anything else", () => {
    expect(parsePoolSpec(undefined)).toEqual({ kind: "fixtures" });
    expect(parsePoolSpec("fixtures")).toEqual({ kind: "fixtures" });
    expect(parsePoolSpec("dataset:/a/b")).toEqual({ kind: "dataset", dir: "/a/b" });
    for (const bad of ["", "bogus", "dataset:", "Dataset:/a", "fixtures:/a"]) expect(() => parsePoolSpec(bad)).toThrow(PoolSpecError);
  });

  it("--pool dataset:DIR draws from that dataset: its shard lines, pool_hash and dataset_hash differ from the default pool's, and the report names them", async () => {
    const d1 = tmp();
    const d2 = tmp();
    const def = await ledgerOf(d1, []);
    const second = await ledgerOf(d2, ["--pool", `dataset:${SECOND}`]);
    expect(def.pool.kind).toBe("fixtures");
    expect(second.pool.kind).toBe("dataset");
    expect(second.pool.dataset_hash).toBe(verifiedDatasetHash(engine, SECOND, FORMAT));
    expect(second.pool.dataset_hash).not.toBe(def.pool.dataset_hash);
    expect(second.pool.pool_hash).not.toBe(def.pool.pool_hash);
    expect(def.pool.pool_hash).toBe(poolHash(pool));
    const lines1 = readShard(join(d1, "s.jsonl")) as CampaignBattle[];
    const lines2 = readShard(join(d2, "s.jsonl")) as CampaignBattle[];
    expect(lines1.every((b) => b.source.pool_hash === def.pool.pool_hash)).toBe(true);
    expect(lines2.every((b) => b.source.pool_hash === second.pool.pool_hash)).toBe(true);
    // The teams of the same battle indices come from the other pool.
    expect(lines2.map((b) => b.team_hashes)).not.toEqual(lines1.map((b) => b.team_hashes));
    // --dataset is the same as --pool dataset:, and the report on disk is the returned one.
    const d3 = tmp();
    expect((await ledgerOf(d3, ["--dataset", SECOND])).pool).toEqual(second.pool);
    expect(JSON.parse(readFileSync(join(d2, "r.json"), "utf8")).pool).toEqual(second.pool);
    // The configured excluded abilities keep teams out of the corpus, and the report says how many and which.
    expect(second.pool.excluded_abilities).toEqual(expect.arrayContaining(["Illusion"]));
    expect(second.pool.teams + second.pool.excluded_teams).toBeGreaterThan(0);
    // A shard of the default pool is not resumed under the other pool.
    await expect(runCampaign(["shard", ...base, "--pool", `dataset:${SECOND}`, "--shard", "0/1", "--battles", "2", "--out", join(d1, "s.jsonl")], ROOT, undefined, seams)).rejects.toThrow("another corpus");
  }, 600_000);

  it("refuses an evaluation-only dataset and a dataset whose records or manifest were doctored", async () => {
    const out = join(tmp(), "s.jsonl");
    const run = (dir: string) => runCampaign(["shard", ...base, "--pool", `dataset:${dir}`, "--shard", "0/1", "--battles", "1", "--out", out], ROOT, undefined, seams);
    // Evaluation-only, otherwise consistent: the manifest is rewritten and hashes.json re-pointed at it, so the dataset reader accepts it
    // and the refusal is the pool's own (loop-pool), not a manifest or hash mismatch.
    const evalOnly = join(scratch, "eval-only");
    cpSync(SECOND, evalOnly, { recursive: true });
    const manifest = JSON.parse(readFileSync(join(evalOnly, "manifest.json"), "utf8")) as Record<string, unknown>;
    const marked = { ...manifest, evaluation_only: { d_team: 1, near_references: 0 } };
    writeFileSync(join(evalOnly, "manifest.json"), JSON.stringify(marked));
    const hashes = JSON.parse(readFileSync(join(evalOnly, "hashes.json"), "utf8")) as Record<string, unknown>;
    writeFileSync(join(evalOnly, "hashes.json"), JSON.stringify({ ...hashes, manifest_hash: recordHash(marked as never) }));
    await expect(run(evalOnly)).rejects.toThrow("the dataset is evaluation-only (ADR-020 section 7) and cannot supply a training pool");
    // A manifest edited without its hash index being re-pointed is refused by the reader before the pool is asked.
    const stale = join(scratch, "eval-only-stale");
    cpSync(SECOND, stale, { recursive: true });
    writeFileSync(join(stale, "manifest.json"), JSON.stringify(marked));
    await expect(run(stale)).rejects.toThrow("hashes.json does not list the hashes of the committed records and manifest");
    // A record swapped for another team's: the dataset's own checks refuse it.
    const doctored = join(scratch, "doctored");
    cpSync(SECOND, doctored, { recursive: true });
    const file = existsSync(join(doctored, "records.training.jsonl")) ? "records.training.jsonl" : "teams-dev.jsonl";
    const lines = readFileSync(join(doctored, file), "utf8").split("\n").filter((l) => l !== "");
    const first = JSON.parse(lines[0] as string) as { paste: string };
    first.paste = first.paste.replace(/EVs: .*\n/, "EVs: 1 HP\n");
    writeFileSync(join(doctored, file), `${[JSON.stringify(first), ...lines.slice(1)].join("\n")}\n`);
    await expect(run(doctored)).rejects.toThrow();
    // A directory that is no dataset.
    await expect(run(join(scratch, "nothing"))).rejects.toThrow();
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
    const shard = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    expect(shard.map((b) => b.difference)).toEqual(Array(6).fill(null));
    const report = (await runCampaign(["ledger", "--fork-commit", fork, "--shards", join(d, "s.jsonl"), "--battles", "6", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--regression", ...native], ROOT)) as { regression: { battles: number; differences: number }[] };
    expect(report.regression[0]?.battles).toBeGreaterThan(100);
    expect(JSON.stringify(report.regression[0]), "the regression corpus replays with no difference").toContain('"differences":0');
  }, 1_800_000);
});

describe("the teams the native engine refuses", () => {
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  const REFUSAL = { kind: "item" as const, id: "mirrorherb", entity: "item:mirrorherb" };
  // A stand-in verdict: every seventh team of what it is asked is refused (the engine's verdict is a function of the team alone).
  const refusals = (teams: readonly unknown[]) => teams.map((_, i) => (i % 7 === 0 ? REFUSAL : null));
  const seams = { native: stand as never, refusals, regression_limit: 4 };
  const base = ["--fork-commit", COMMIT, "--max-turns", "30"];
  type Report = { pool: { teams: number; pool_hash: string; refused?: { teams: number; entities: { entity: string; teams: number }[] } }; regression: { battles: number; refused_battles?: number }[] };
  const refusedTeams = (teams: readonly unknown[]): number => refusals(teams).filter((v) => v !== null).length;

  it("leaves them out of the corpus, names them in the shard lines and the report, and never plays one", async () => {
    const d = tmp();
    await runCampaign(["shard", ...base, "--shard", "0/1", "--battles", "3", "--out", join(d, "s.jsonl")], ROOT, undefined, seams);
    const lines = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    const left = refusedTeams(pool.teams);
    expect(left).toBeGreaterThan(0);
    const kept = pool.hashes.filter((_, i) => i % 7 !== 0);
    for (const b of lines) {
      expect(b.source.refused).toEqual({ teams: left, entities: [{ entity: "item:mirrorherb", teams: left }] });
      expect(b.source.pool_hash).not.toBe(poolHash(pool));
      expect(kept).toContain(b.team_hashes.p1);
      expect(kept).toContain(b.team_hashes.p2);
    }
    const report = (await runCampaign(["ledger", ...base, "--shards", join(d, "s.jsonl"), "--battles", "3", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", FORK.dir, "--regression"], ROOT, undefined, seams)) as Report;
    expect(report.pool.teams).toBe(pool.hashes.length - left);
    expect(report.pool.refused).toEqual({ teams: left, entities: [{ entity: "item:mirrorherb", teams: left }] });
    expect(report.regression[0]?.refused_battles).toBeGreaterThan(0);
    expect((report.regression[0]?.battles ?? 0) + (report.regression[0]?.refused_battles ?? 0)).toBe(4);
  }, 600_000);

  it("is today's bytes when the engine refuses nothing, and the ledger refuses shards drawn under another verdict", async () => {
    const d = tmp();
    const none = { native: stand as never, refusals: (teams: readonly unknown[]) => teams.map(() => null), regression_limit: 1 };
    await runCampaign(["shard", ...base, "--shard", "0/1", "--battles", "1", "--out", join(d, "s.jsonl")], ROOT, undefined, none);
    const [line] = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    // The source names the engine's shown-species table the exercised species were read with (a hidden forme exercises the set's species).
    expect(line?.source).toEqual({ fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30, shown_species: shownSpeciesHash({ shown_as: shownSpecies(FORMAT) }), sources_sha256: ledgerSourcesHash(ROOT) });
    // The ledger re-derives the verdicts: shards drawn with no refusal do not stand under a verdict that refuses some.
    await expect(runCampaign(["ledger", ...base, "--shards", join(d, "s.jsonl"), "--battles", "1", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", FORK.dir], ROOT, undefined, seams)).rejects.toThrow("another corpus");
    // A line read without the table (an older shard: the species as shown) is another corpus: the two readings never mix in a ledger.
    const older = { ...(line as CampaignBattle), source: { ...(line as CampaignBattle).source } };
    delete older.source.shown_species;
    writeFileSync(join(d, "old.jsonl"), `${JSON.stringify(older)}\n`);
    await expect(runCampaign(["ledger", ...base, "--shards", join(d, "old.jsonl"), "--battles", "1", "--out", join(d, "l2.jsonl"), "--report", join(d, "r2.json"), "--fork-dir", FORK.dir], ROOT, undefined, none)).rejects.toThrow("another corpus");
  }, 300_000);

  it("fails closed: a refused team that reaches native play is a refusal difference, never a played battle", async () => {
    const refuses = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined, start: (batch: readonly unknown[]) => batch.map(() => ({ ok: false, error: new Error("the server refused the call (unsupported item mirrorherb (Garchomp): x)") })) });
    const d = tmp();
    await runCampaign(["shard", ...base, "--shard", "0/1", "--battles", "1", "--out", join(d, "s.jsonl")], ROOT, undefined, { native: refuses as never, refusals: (teams: readonly unknown[]) => teams.map(() => null) });
    const [line] = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    expect(line?.difference?.kind).toBe("refusal");
  }, 300_000);
});

describe("the refused teams, asked once for every shard", () => {
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  const REFUSAL = { kind: "item" as const, id: "mirrorherb", entity: "item:mirrorherb" };
  const base = ["--fork-commit", COMMIT];
  let asked = 0;
  const refusals = (teams: readonly unknown[]) => {
    asked += 1;
    return teams.map((_, i) => (i % 7 === 0 ? REFUSAL : null));
  };
  const seams = { native: stand as never, refusals, regression_limit: 1, native_sha256: "a".repeat(64) };
  const shard = (file: string, out: string) => ["shard", ...base, "--max-turns", "30", "--shard", "0/1", "--battles", "2", "--refusals", file, "--out", out];

  it("gives a shard the same battles as asking the engine itself, without asking it", async () => {
    const d = tmp();
    const file = join(d, "refused.json");
    const left = Math.ceil(pool.hashes.length / 7);
    asked = 0;
    expect(await runCampaign(["refusals", ...base, "--out", file], ROOT, undefined, seams)).toEqual({ teams: pool.hashes.length, refused: left, kept: false });
    expect(await runCampaign(["refusals", ...base, "--out", file], ROOT, undefined, seams)).toEqual({ teams: pool.hashes.length, refused: left, kept: true });
    expect(asked).toBe(1);
    await runCampaign(shard(file, join(d, "shared.jsonl")), ROOT, undefined, seams);
    expect(asked).toBe(1);
    await runCampaign(shard(file, join(d, "own.jsonl")).filter((w) => w !== "--refusals" && w !== file), ROOT, undefined, seams);
    expect(asked).toBe(2);
    const played = (name: string) => readShard(join(d, name)).map((b) => ({ ...b, ms: undefined }));
    expect(played("shared.jsonl")).toHaveLength(2);
    expect(played("shared.jsonl")).toEqual(played("own.jsonl"));
  }, 600_000);

  it("stops a shard whose native build or engine commit is another, and asks again only in its own step", async () => {
    const d = tmp();
    const file = join(d, "refused.json");
    await runCampaign(["refusals", ...base, "--out", file], ROOT, undefined, seams);
    asked = 0;
    const other = { ...seams, native_sha256: "b".repeat(64) };
    await expect(runCampaign(shard(file, join(d, "s.jsonl")), ROOT, undefined, other)).rejects.toThrow("made with another native_sha256");
    await expect(runCampaign(shard(file, join(d, "s.jsonl")).map((w) => (w === COMMIT ? "c".repeat(40) : w)), ROOT, undefined, seams)).rejects.toThrow("made with another fork_commit");
    await expect(runCampaign(shard(join(d, "none.json"), join(d, "s.jsonl")), ROOT, undefined, seams)).rejects.toThrow("missing or cannot be read");
    expect(asked).toBe(0);
    expect(existsSync(join(d, "s.jsonl"))).toBe(false);
    expect(await runCampaign(["refusals", ...base, "--out", file], ROOT, undefined, other)).toMatchObject({ kept: false });
    await runCampaign(shard(file, join(d, "s.jsonl")), ROOT, undefined, other);
    expect(asked).toBe(1);
  }, 600_000);

  it("is taken by no step but the shard, and made only from an engine that can be asked", async () => {
    const d = tmp();
    const ledger = ["ledger", ...base, "--shards", "s", "--battles", "1", "--out", join(d, "l"), "--report", join(d, "r"), "--refusals", "x"];
    await expect(runCampaign(ledger, ROOT, undefined, seams)).rejects.toThrow("--refusals goes with shard only");
    await expect(runCampaign(["refusals", ...base, "--out", join(d, "x")], ROOT, undefined, { native: stand as never, native_sha256: "a".repeat(64) })).rejects.toThrow("can be asked");
    // without a stand-in the hash is that of the module itself
    await expect(runCampaign(["refusals", ...base, "--native-module", join(d, "no"), "--out", join(d, "x")], ROOT)).rejects.toThrow("the native module is not installed");
  }, 300_000);
});

describe("the host step, by which a command that starts shards learns what it plays with", () => {
  it("names the pinned commit and one hash over the module and its data", async () => {
    const root = mkdtempSync(join(tmpdir(), "campaign-host-"));
    await expect(runCampaign(["host"], root)).rejects.toThrow("the native module is not installed");
    const at = (path: string, text: string): void => {
      mkdirSync(dirname(join(root, ".tmp/ninjask", path)), { recursive: true });
      writeFileSync(join(root, ".tmp/ninjask", path), text);
    };
    at("python/engine/core.so", "one build");
    at("data/format/x.json", "{}");
    const host = campaignHost(root);
    expect(await runCampaign(["host"], root)).toEqual(host);
    expect(Object.keys(host)).toEqual(["fork_commit", "native_sha256", "build_sha256"]);
    expect(host.fork_commit).toBe(PINNED_NINJASK_COMMIT);
    expect(host.native_sha256).toMatch(/^[0-9a-f]{64}$/);
    // what a start leaves behind is no part of it; another build, or other data, is another hash
    at("python/engine/__pycache__/x.pyc", "compiled");
    expect(campaignHost(root)).toEqual(host);
    at("data/format/x.json", "[]");
    expect(campaignHost(root).native_sha256).not.toBe(host.native_sha256);
    at("data/format/x.json", "{}");
    at("python/engine/core.so", "another build");
    expect(campaignHost(root).native_sha256).not.toBe(host.native_sha256);
  });
});
