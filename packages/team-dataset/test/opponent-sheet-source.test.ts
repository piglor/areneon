// The opponent sheet option of a run at this checkout is the one the generation's own set-up accepts, and the script prints it.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { readTrainingRunConfig, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { sheetSetup } from "../../showdown-bridge/src/league-generation.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { opponentSheetSource } from "../src/opponent-sheet-source.ts";
import { engine } from "./support.ts";

const speedTest = JSON.parse(readFileSync(new URL("../../../config/training/colab-speed-test-inputs.json", import.meta.url), "utf8")) as TrainingRunConfig;
const withOption = (option: unknown): TrainingRunConfig =>
  readTrainingRunConfig({ ...speedTest, model: { ...speedTest.model, encoder: { ...speedTest.model.encoder, options: { ...speedTest.model.encoder.options, opponent_sheet: option } } } });

describe("opponentSheetSource", () => {
  it("names the belief a generation of the speed test's config sets up, where the committed placeholder is refused", () => {
    const option = opponentSheetSource(engine);
    expect(sheetSetup(engine, withOption(option), createBeliefFeatures)?.statement).toBeDefined();
    expect(() => sheetSetup(engine, speedTest, createBeliefFeatures)).toThrow("opponent sheet source");
  });

  it("is what the script prints", () => {
    const script = fileURLToPath(new URL("../scripts/opponent-sheet-source.ts", import.meta.url));
    expect(JSON.parse(execFileSync(process.execPath, [script], { encoding: "utf8" }))).toEqual(opponentSheetSource(engine));
  }, 120_000);
});
