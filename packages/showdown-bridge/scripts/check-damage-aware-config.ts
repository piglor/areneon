// Check config/baselines/damage-aware.<version>.json against the pinned engine's team vocabulary
// (ADR-018 section 3). Part of `make ts`.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { beliefConfigHash, readBeliefConfig } from "../src/belief-config.ts";
import { DAMAGE_AWARE_CONFIG_DIR, loadDamageAwareConfig, loadDamageAwareConfigV2 } from "../src/damage-aware-config.ts";
import { loadEngine } from "../src/engine.ts";
import { goldenTeamVocabulary } from "../src/golden.ts";
import { readUsagePrior, usagePriorHash } from "../src/usage-prior.ts";

const engine = loadEngine();
// The committed vocabulary is the pinned engine's: team-vocabulary.test.ts holds it equal to a fresh export.
const vocabulary = goldenTeamVocabulary();
const files = readdirSync(DAMAGE_AWARE_CONFIG_DIR).filter((file) => /^damage-aware\.v\d+\.json$/.test(file));
let failed = files.length === 0 || vocabulary.showdown_commit !== engine.commit;
if (vocabulary.showdown_commit !== engine.commit) console.error("the committed team vocabulary is for another engine commit");
for (const file of files) {
  try {
    const version = file.replace(/^damage-aware\.(v\d+)\.json$/, "$1");
    if (version === "v1") {
      // v1 plays the legacy (reversed) choice-location numbering: it never says `target_convention`.
      if (loadDamageAwareConfig(version, vocabulary).target_convention !== undefined) throw new Error("v1 must not select a target convention (it is kept bug-for-bug)");
    } else if (version === "v3") {
      // v3 is v1's values with the engine's target convention (#1180); nothing else may differ.
      const v1 = loadDamageAwareConfig("v1", vocabulary);
      const v3 = loadDamageAwareConfig(version, vocabulary);
      const { target_convention, ...rest } = v3;
      if (target_convention !== "engine") throw new Error("v3 must select the engine's target convention");
      if (!isDeepStrictEqual(rest, v1)) throw new Error("v3 must equal v1 in every value but the target convention");
    } else if (version === "v4") {
      // v4 is v3's values plus the two situational weights (#1329); nothing else may differ.
      const v3 = loadDamageAwareConfig("v3", vocabulary);
      const v4 = loadDamageAwareConfig(version, vocabulary);
      const { situational, ...rest } = v4;
      if (situational === undefined) throw new Error("v4 must carry the situational weights");
      if (!isDeepStrictEqual(rest, v3)) throw new Error("v4 must equal v3 in every value but the situational weights");
    } else if (version === "v5") {
      // v5 is v4's values plus success scaling (#1344); nothing else may differ, and v4 must not carry the field.
      const v4 = loadDamageAwareConfig("v4", vocabulary);
      const v5 = loadDamageAwareConfig(version, vocabulary);
      if (v4.success_scaling !== undefined) throw new Error("v4 must not carry success scaling");
      const { success_scaling, ...rest } = v5;
      if (success_scaling !== "engine") throw new Error("v5 must select engine success scaling");
      if (!isDeepStrictEqual(rest, v4)) throw new Error("v5 must equal v4 in every value but success scaling");
    } else if (version === "v6") {
      // v6 is v5's values plus the stall failure cost (#1380); nothing else may differ, and v5 must not carry the field.
      const v5 = loadDamageAwareConfig("v5", vocabulary);
      const v6 = loadDamageAwareConfig(version, vocabulary);
      if (v5.stall_failure_cost !== undefined) throw new Error("v5 must not carry a stall failure cost");
      const { stall_failure_cost, ...rest } = v6;
      if (stall_failure_cost !== "threat") throw new Error("v6 must select the threat stall failure cost");
      if (!isDeepStrictEqual(rest, v5)) throw new Error("v6 must equal v5 in every value but the stall failure cost");
    } else if (version === "v7") {
      // v7 is v6's values plus the stall tie break (#1392); nothing else may differ, and v6 must not carry the field.
      const v6 = loadDamageAwareConfig("v6", vocabulary);
      const v7 = loadDamageAwareConfig(version, vocabulary);
      if (v6.stall_tie_break !== undefined) throw new Error("v6 must not carry a stall tie break");
      const { stall_tie_break, ...rest } = v7;
      if (stall_tie_break !== "avoid_failing") throw new Error("v7 must select the avoid_failing stall tie break");
      if (!isDeepStrictEqual(rest, v6)) throw new Error("v7 must equal v6 in every value but the stall tie break");
    } else if (version === "v2") {
      // The belief record names the prior and the belief config by hash: the committed files must be those.
      const record = loadDamageAwareConfigV2(vocabulary);
      const dir = join(DAMAGE_AWARE_CONFIG_DIR, "..", "opponent-model", record.format_id);
      const prior = readUsagePrior(JSON.parse(readFileSync(join(dir, "generator-matched.uniform-v1.27c735b6.json"), "utf8")), vocabulary);
      const belief = readBeliefConfig(JSON.parse(readFileSync(join(dir, "belief.v1.json"), "utf8")), vocabulary);
      if (usagePriorHash(prior) !== record.assumed_set.prior_hash) throw new Error("the committed usage prior is not the one the record names");
      if (beliefConfigHash(belief) !== record.assumed_set.belief_config_hash) throw new Error("the committed belief config is not the one the record names");
      // The belief config with damage evidence (ticket #1132) is read against the vocabulary too; no record names it yet.
      if (readBeliefConfig(JSON.parse(readFileSync(join(dir, "belief.damage-v1.json"), "utf8")), vocabulary).damage_evidence === undefined) throw new Error("belief.damage-v1.json must carry damage_evidence");
      // The belief config with damage and speed-order evidence (ticket #1133), likewise unnamed by any record: the evidence is off in belief.v1.json.
      const evidence = readBeliefConfig(JSON.parse(readFileSync(join(dir, "belief.speed-v1.json"), "utf8")), vocabulary);
      if (evidence.damage_evidence === undefined || evidence.speed_evidence === undefined) throw new Error("belief.speed-v1.json must carry damage_evidence and speed_evidence");
    } else throw new Error("no reader for this record version");
  } catch (error) {
    console.error(`${file}: ${(error as Error).message}`);
    failed = true;
  }
}
if (failed) process.exit(1);
console.log("damage-aware configs: ok");
