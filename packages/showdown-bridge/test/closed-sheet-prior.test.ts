// The closed-sheet opponent belief prior of the active regulation: one named place, and the belief resolves its prior
// from the record that names it by hash.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { exportEngineData } from "../src/engine-data.ts";
import { loadEngine } from "../src/engine.ts";
import { CLOSED_SHEET_GENERATOR_FILE, CLOSED_SHEET_PRIOR_FILE, ClosedSheetPriorError, readPriorNamedByHash } from "../src/closed-sheet-prior.ts";
import { generatorConfigHash } from "../src/generator-prior.ts";
import { loadDamageAwareConfigV2 } from "../src/damage-aware-config.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { readTeamGeneratorConfig } from "../src/team-records.ts";
import { readUsagePrior, usagePriorHash } from "../src/usage-prior.ts";

const ROOT = join(import.meta.dirname, "..", "..", "..");
const DIR = join(ROOT, "config", "opponent-model", GOLDEN_FORMAT);
const vocabulary = goldenTeamVocabulary();

describe("the closed-sheet prior", () => {
  it("is the 70/30 mixture prior, and the active v2 record names exactly it by hash", () => {
    expect(CLOSED_SHEET_PRIOR_FILE).toBe("generator-matched.mixture-r-v1.a2eddd7d.json");
    const named = readUsagePrior(JSON.parse(readFileSync(join(DIR, CLOSED_SHEET_PRIOR_FILE), "utf8")), vocabulary);
    expect(loadDamageAwareConfigV2(vocabulary).assumed_set.prior_hash).toBe(usagePriorHash(named));
  });

  it("is resolved from the hash a record names, whichever generator-matched file holds it", () => {
    const hash = loadDamageAwareConfigV2(vocabulary).assumed_set.prior_hash;
    const found = readPriorNamedByHash(DIR, vocabulary, hash);
    expect(found.file).toBe(CLOSED_SHEET_PRIOR_FILE);
    expect(usagePriorHash(found.prior)).toBe(hash);
    const uniform = readPriorNamedByHash(DIR, vocabulary, "5492788e560265a26ed5cc87b20fb073cd4b3f46b4d04830b4ccf53ddc3c8e8a");
    expect(uniform.file).toBe("generator-matched.uniform-v1.a2eddd7d.json");
  });

  it("refuses a hash no committed prior has, naming the rule and not a value", () => {
    expect(() => readPriorNamedByHash(DIR, vocabulary, "0".repeat(64))).toThrow(ClosedSheetPriorError);
    expect(() => readPriorNamedByHash(DIR, vocabulary, "0".repeat(64))).toThrow(/no committed generator-matched prior has the hash the record names/);
  });

  it("is derived from the generator config the sampler uses", () => {
    const table = exportEngineData(loadEngine(), GOLDEN_FORMAT);
    const generator = readTeamGeneratorConfig(JSON.parse(readFileSync(join(ROOT, "config", "teams", GOLDEN_FORMAT, CLOSED_SHEET_GENERATOR_FILE), "utf8")), table);
    const prior = readUsagePrior(JSON.parse(readFileSync(join(DIR, CLOSED_SHEET_PRIOR_FILE), "utf8")), vocabulary);
    expect(prior.source.kind === "generator-matched" && prior.source.generator_config_hash).toBe(generatorConfigHash(generator));
  });
});
