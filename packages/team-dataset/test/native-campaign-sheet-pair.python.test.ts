// The campaign's learned-pair mix with a pair that reads the opponent sheet, end to end on CPU: a tiny single-lineage run is trained for one
// generation, and its pair plays the pair battles of a shard behind the real policy worker, with blocks of the source the run config names.
// Showdown stands in for the native engine. Needs the project's Python environment (skipped without it, unless
// ARENEON_REQUIRE_PYTHON_WORKER=1, which the typescript CI job sets).
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { activeFormatSample, goldenTeamVocabulary, resolveFormat, showdownBattleBackend } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { type CampaignBattle } from "../src/native-campaign.ts";
import { pairWorker, readShard, runCampaign } from "../src/native-campaign-cli.ts";
import { readPairIdentity } from "../src/native-campaign-pair.ts";
import { DATA, json, loop, PYTHON, ROOT, SOURCE } from "./support/progress-run.ts";
import { engine, FORMAT } from "./support.ts";

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("the pair mix with a pair that reads the opponent sheet", () => {
  let dir: string;
  let run: string;
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "areneon-sheet-pair-"));
    run = join(dir, "run");
    const tiny = activeFormatSample(json<{ model: { encoder: Record<string, unknown> } }>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
    const hash = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, FORMAT).manifest }).features_hash;
    const config = {
      ...tiny,
      team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) },
      model: { ...tiny.model, encoder: { ...tiny.model.encoder, options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hash } } } },
    };
    writeFileSync(join(dir, "config.json"), JSON.stringify(config));
    loop("run", "--config", join(dir, "config.json"), "--run-dir", run, "--engine-data", DATA, "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON);
  }, 600_000);
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it("plays the pair battles with blocks, counts them, and the ledger takes the shard; a single-lineage run needs no member", async () => {
    const seams = { native: (() => Object.assign(showdownBattleBackend(engine), { close: () => undefined })) as never, regression_limit: 1 };
    const out = join(dir, "s.jsonl");
    const args = ["shard", "--fork-commit", "a".repeat(40), "--max-turns", "20", "--pair-run-dir", run, "--pair-generation", "1", "--pair-python", PYTHON, "--shard", "0/1", "--battles", "8", "--out", out];
    const made = (await runCampaign(args, ROOT, undefined, seams)) as { written: number; sheets?: { requests: number; refused: number } };
    expect(made.written).toBe(8);
    const lines = readShard(out) as CampaignBattle[];
    expect(lines.map((b) => b.battle_id.split("/")[1])).toEqual(["uniform-all", "random-legal", "pending-first", "pair", "uniform-all", "random-legal", "pending-first", "pair"]);
    expect(lines.map((b) => b.difference)).toEqual(lines.map(() => null));
    expect(lines[0]?.source.actor_mix?.pair?.member).toBeNull();
    // every request of the two pair battles, Team Preview included, had a block
    expect(made.sheets?.requests).toBeGreaterThan(8);
    expect(made.sheets?.refused).toBe(0);
  }, 900_000);

  it("refuses a run config whose sheet source this checkout does not compute, before a worker starts", async () => {
    const identity = readPairIdentity(run, 1, null, PYTHON, DATA);
    const other = mkdtempSync(join(dir, "other-"));
    const config = JSON.parse(readFileSync(join(run, "run-config.json"), "utf8")) as { model: { encoder: { options: { opponent_sheet: { feature_set_hash: string } } } } };
    config.model.encoder.options.opponent_sheet.feature_set_hash = "0".repeat(64);
    writeFileSync(join(other, "run-config.json"), JSON.stringify(config));
    await expect(pairWorker(engine, other, "/no/python", undefined, identity)).rejects.toThrow(/opponent sheet source .* which this checkout computes as/);
  }, 120_000);
});
