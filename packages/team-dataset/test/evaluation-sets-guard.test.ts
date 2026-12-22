// No training pool is made of a recorded evaluation set. The recorded sets are too large to generate here, so the committed fixture dataset is
// listed in their place.
import { join } from "node:path";
import { activeFormatSample, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetTeamPool, readPoolDetail } from "../src/loop-pool.ts";
import { datasetValidationPool } from "../src/progress-pool.ts";
import { engine, FORMAT } from "./support.ts";

const listed = vi.hoisted(() => ({ hashes: new Set<string>() }));
vi.mock("../src/evaluation-teams.ts", () => ({ evaluationDatasetHashes: () => listed.hashes }));
afterEach(() => listed.hashes.clear());

describe("a recorded evaluation set", () => {
  const path = join(DATASETS_DIR(FORMAT), "fixtures-v1");
  const dataset_hash = verifiedDatasetHash(engine, path, FORMAT);
  const tiny = activeFormatSample(JSON.parse(readFileSync(join(import.meta.dirname, "../../../fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as Record<string, unknown>;
  const config = readTrainingRunConfig({ ...tiny, team_dataset: { path, dataset_hash } });

  it("supplies no training pool, by a run config or by its directory, and is still played as an evaluation dataset", () => {
    listed.hashes.add(dataset_hash);
    expect(() => datasetTeamPool(engine, config)).toThrow("recorded evaluation sets");
    expect(() => readPoolDetail(engine, config, path)).toThrow("recorded evaluation sets");
    expect(datasetValidationPool(engine, config).teams.length).toBeGreaterThan(0);
  });

  it("does not stop another dataset", () => {
    listed.hashes.add("0".repeat(64));
    expect(datasetTeamPool(engine, config).teams.length).toBeGreaterThan(0);
  });
});
