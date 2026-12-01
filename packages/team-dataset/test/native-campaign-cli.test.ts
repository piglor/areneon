// The campaign's shard and ledger commands: the shard loop (resumable, ordered by index), the ledger from shards, the usage errors, and
// the real command against the built module where it is given.
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { readAdmissionLines } from "@areneon/differential";
import { loadEngine, showdownBattleBackend } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { loadInteractionClasses, freshSpec, traceOf } from "../src/differential-battle.ts";
import { campaignSeed } from "../src/native-campaign.ts";
import { CampaignUsageError, readShard, runCampaign, runShard } from "../src/native-campaign-cli.ts";
import { armPool } from "../src/native-engine-arm-cli.ts";

const FORMAT = "gen9championsvgc2026regmc";
const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const engine = loadEngine();
const COMMIT = "63b789094ffb77dad98bc726834f3d4751279215";
const PY = process.env.ARENEON_NINJASK_PYTHON;
const DATA = process.env.ARENEON_NINJASK_DATA;
const MODULE = process.env.ARENEON_NINJASK_PYTHONPATH;
const HAVE_NATIVE = PY !== undefined && DATA !== undefined && MODULE !== undefined && existsSync(join(DATA, "format", `${FORMAT}.json`));
const dir = (): string => mkdtempSync(join(tmpdir(), "campaign-"));

let pool: ReturnType<typeof armPool>;
beforeAll(() => {
  pool = armPool(engine);
}, 120_000);

const ports = (lines: string[] = []) => ({
  record: async (index: number) => ({ trace: await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, index, FORMAT, 30)), ms: 1.4 }),
  // The pinned engine's own backend stands in for the native one: no module needed, and its answers equal the traces' by construction.
  natural: showdownBattleBackend(engine) as never,
  forced: showdownBattleBackend(engine) as never,
  classes: loadInteractionClasses(),
  log: (l: string) => void lines.push(l),
});

describe("a shard", () => {
  it("compares battles k, k + s, ... in order, one line each, and resumes without redoing a battle", async () => {
    const out = join(dir(), "s.jsonl");
    const lines: string[] = [];
    expect(await runShard(ports(lines), [1, 2], 6, out)).toBe(3);
    expect(readShard(out).map((b) => b.index)).toEqual([1, 3, 5]);
    expect(lines).toHaveLength(3);
    expect(readShard(out).every((b) => b.difference === null && b.steps > 2 && b.ms.record === 1)).toBe(true);
    expect(await runShard(ports(), [1, 2], 6, out)).toBe(0);
    expect(await runShard(ports(), [1, 2], 8, out)).toBe(1);
    expect(readShard(out).map((b) => b.index)).toEqual([1, 3, 5, 7]);
  }, 300_000);
  it("reads a missing file as no battles", () => {
    expect(readShard(join(dir(), "none.jsonl"))).toEqual([]);
  });
});

describe("the ledger command", () => {
  it("builds the ledger and a counts report from shards read in any order (too few battles admit nothing)", async () => {
    const d = dir();
    await runShard(ports(), [0, 2], 4, join(d, "a.jsonl"));
    await runShard(ports(), [1, 2], 4, join(d, "b.jsonl"));
    const args = (shards: string, out: string) => ["ledger", "--fork-commit", COMMIT, "--shards", shards, "--battles", "4", "--out", join(d, out), "--report", join(d, `${out}.report.json`), "--fork-dir", join(ROOT, "vendor/ninjask")];
    const report = (await runCampaign(args(`${join(d, "a.jsonl")},${join(d, "b.jsonl")}`, "l1.jsonl"), ROOT)) as { admission_hash: string; entities: { admitted: number }; native_share_ppm: number; fresh: { battles: number } };
    const reversed = (await runCampaign(args(`${join(d, "b.jsonl")},${join(d, "a.jsonl")}`, "l2.jsonl"), ROOT)) as { admission_hash: string };
    expect(report.fresh.battles).toBe(4);
    expect(report.admission_hash).toBe(reversed.admission_hash);
    expect(readFileSync(join(d, "l1.jsonl"), "utf8")).toBe(readFileSync(join(d, "l2.jsonl"), "utf8"));
    expect(readAdmissionLines(readFileSync(join(d, "l1.jsonl"), "utf8"), { showdown_commit: engine.commit }).tier).toBe("provisional");
    expect(report.entities.admitted).toBe(0);
    expect(report.native_share_ppm).toBe(0);
    expect(JSON.parse(readFileSync(join(d, "l1.jsonl.report.json"), "utf8")).admission_hash).toBe(report.admission_hash);
  }, 600_000);
});

describe("the commands over a stand-in backend", () => {
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  it("runs a shard and a ledger with a regression corpus of the committed battles", async () => {
    const d = dir();
    const seams = { native: stand as never, regression_limit: 4 };
    const out = (await runCampaign(["shard", "--fork-commit", COMMIT, "--shard", "0/1", "--battles", "3", "--out", join(d, "s.jsonl")], ROOT, undefined, seams)) as { written: number };
    expect(out.written).toBe(3);
    const report = (await runCampaign(["ledger", "--fork-commit", COMMIT, "--shards", join(d, "s.jsonl"), "--battles", "3", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--regression"], ROOT, undefined, seams)) as { regression: { battles: number; differences: number }[] };
    expect(report.regression).toEqual([{ id: "regression-committed-battles", battles: 4, steps: expect.any(Number), differences: 0 }]);
  }, 600_000);
});

describe("the real native backend of the shard command", () => {
  it("fails when the server does not start", async () => {
    const args = ["shard", "--fork-commit", COMMIT, "--shard", "0/1", "--battles", "1", "--out", join(dir(), "s.jsonl"), "--native-python", "/bin/false", "--native-data", "/nonexistent", "--native-module", "/nonexistent", "--native-start-ms", "300", "--native-threads", "1"];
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
  ])("refuses %j", async (args, message) => {
    await expect(runCampaign(args, ROOT)).rejects.toThrow(CampaignUsageError);
    await expect(runCampaign(args, ROOT)).rejects.toThrow(message);
  }, 120_000);
});

(HAVE_NATIVE ? describe : describe.skip)("the real command on the native backend", () => {
  it("compares fresh battles natural-seed and forced-draw with no difference, then builds a ledger from them", async () => {
    const d = dir();
    const native = ["--native-python", PY as string, "--native-data", DATA as string, "--native-module", MODULE as string];
    const out = (await runCampaign(["shard", "--fork-commit", COMMIT, "--shard", "0/1", "--battles", "6", "--out", join(d, "s.jsonl"), ...native], ROOT)) as { written: number };
    expect(out.written).toBe(6);
    const shard = readShard(join(d, "s.jsonl"));
    expect(shard.map((b) => b.difference)).toEqual(Array(6).fill(null));
    expect(shard.every((b) => b.ms.natural >= 0 && b.ms.forced >= 0)).toBe(true);
    writeFileSync(join(d, "empty"), "");
    const report = (await runCampaign(["ledger", "--fork-commit", COMMIT, "--shards", join(d, "s.jsonl"), "--battles", "6", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--regression", ...native], ROOT)) as { regression: { battles: number; differences: number }[] };
    expect(report.regression[0]?.battles).toBeGreaterThan(100);
    expect(report.regression[0]?.differences).toBe(0);
  }, 1_800_000);
});
