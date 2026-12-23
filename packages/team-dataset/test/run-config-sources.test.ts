// The placeholders of a committed run config become the hashes the generation's own set-up accepts, and nothing else changes.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { computedFeatureSetup, featureSetup, readTrainingRunConfig, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { opponentSheetSource } from "../src/opponent-sheet-source.ts";
import { PLACEHOLDER_HASH, withSourceHashes } from "../src/run-config-sources.ts";
import { engine } from "./support.ts";

const path = fileURLToPath(new URL("../../../config/training/colab-speed-test-inputs.json", import.meta.url));
const sheets = JSON.parse(readFileSync(path, "utf8")) as TrainingRunConfig;
const withOptions = (change: object): TrainingRunConfig => ({ ...sheets, model: { ...sheets.model, encoder: { ...sheets.model.encoder, options: { ...sheets.model.encoder.options, ...change } } } }) as TrainingRunConfig;
const rows = withOptions({ candidate_features: { feature_set: "probe-damage-sheet/1", feature_set_hash: PLACEHOLDER_HASH } });

describe("withSourceHashes", () => {
  it("fills in the sheet source and the damage rows' set, as the generation computes them", () => {
    expect(() => featureSetup(engine, readTrainingRunConfig(rows))).toThrow("which this checkout computes as");
    const filled = withSourceHashes(engine, rows);
    const options = filled.model.encoder.options;
    expect(options?.opponent_sheet).toEqual(opponentSheetSource(engine));
    expect(options?.candidate_features?.feature_set_hash).toBe(computedFeatureSetup(engine, filled)?.found);
    expect(featureSetup(engine, filled)?.statement.feature_set).toBe("probe-damage-sheet/1");
    expect(filled).toEqual(withOptions({ opponent_sheet: options?.opponent_sheet, candidate_features: options?.candidate_features }));
  });

  it("leaves a written hash and a config without sources alone", () => {
    const written = withOptions({ opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: "a".repeat(64) } });
    expect(withSourceHashes(engine, written)).toEqual(written);
    const { sheet_regimes: _, ...closed } = sheets;
    const { options: __, ...encoder } = sheets.model.encoder;
    const plain = { ...closed, model: { ...sheets.model, encoder } };
    expect(withSourceHashes(engine, plain)).toEqual(plain);
  });

  it("is what the script prints", () => {
    const script = fileURLToPath(new URL("../scripts/run-config-sources.ts", import.meta.url));
    expect(JSON.parse(execFileSync(process.execPath, [script, "--config", path], { encoding: "utf8" }))).toEqual(withSourceHashes(engine, sheets));
  }, 120_000);
});
