import { CLOSED_SHEET_PRIOR_FILE } from "../src/closed-sheet-prior.ts";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { jcs, type Json } from "../src/canonical-json.ts";
import {
  DAMAGE_AWARE_CONFIG_DIR,
  type DamageAwareConfig,
  DamageAwareConfigError,
  damageAwareConfigHash,
  loadDamageAwareConfig,
  loadDamageAwareConfigV2,
  readDamageAwareConfig,
  readDamageAwareConfigV2,
} from "../src/damage-aware-config.ts";
import { beliefConfigHash, readBeliefConfig } from "../src/belief-config.ts";
import { goldenTeamVocabulary } from "../src/golden.ts";
import { sha256Hex } from "../src/rules.ts";
import { readUsagePrior, usagePriorHash } from "../src/usage-prior.ts";
import { activeFormatSample } from "../src/active-sample.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const vocabulary = goldenTeamVocabulary();
const config = loadDamageAwareConfig("v1", vocabulary);
// The samples are frozen at the sample engine's format: each is read for the active format, except the one that names another.
const sample = (kind: string, name: string, contract = "damage-aware-config"): unknown => {
  const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, "v1", contract, kind, `${name}.json`), "utf8")) as { format_id?: unknown };
  return name === "other-format" || typeof raw.format_id !== "string" ? raw : activeFormatSample(raw);
};
const OPPONENT_MODEL_DIR = join(DAMAGE_AWARE_CONFIG_DIR, "..", "opponent-model", vocabulary.format_id);
const edited = (change: (copy: DamageAwareConfig) => void): DamageAwareConfig => {
  const copy = structuredClone(config);
  change(copy);
  return copy;
};

describe("the committed config", () => {
  it("holds the v1 to v5 records in config/baselines, reads against the vocabulary and equals the corpus sample", () => {
    expect(readdirSync(DAMAGE_AWARE_CONFIG_DIR)).toEqual(["damage-aware.v1.a2eddd7d.json", "damage-aware.v1.json", "damage-aware.v2.27c735b6.json", "damage-aware.v2.a2eddd7d.json", "damage-aware.v2.json", "damage-aware.v3.a2eddd7d.json", "damage-aware.v3.json", "damage-aware.v4.a2eddd7d.json", "damage-aware.v4.json", "damage-aware.v5.a2eddd7d.json", "damage-aware.v5.json", "damage-aware.v6.a2eddd7d.json", "damage-aware.v6.json", "damage-aware.v7.a2eddd7d.json", "damage-aware.v7.json"]);
    expect(config).toEqual(sample("valid", "v1"));
  });

  it("hashes as the SHA-256 of its JCS bytes", () => {
    expect(damageAwareConfigHash(config)).toBe(sha256Hex(jcs(config as unknown as Json)));
    expect(damageAwareConfigHash(edited((c) => (c.epsilon_ppm = 1)))).not.toBe(damageAwareConfigHash(config));
  });

  it("evaluates with no exploration", () => {
    expect(config.epsilon_ppm).toBe(0);
  });
});

describe("the situational weights of damage-aware@v4 (#1329)", () => {
  const v4 = loadDamageAwareConfig("v4", vocabulary);
  it("the committed record is v3 plus the two weights, and equals the corpus sample", () => {
    const { situational, ...rest } = v4;
    expect(situational).toEqual({ switch_value_ppm: 1_000_000, protect_value_ppm: 600_000 });
    expect(rest).toEqual(loadDamageAwareConfig("v3", vocabulary));
    expect(v4).toEqual(sample("valid", "v4"));
    expect(damageAwareConfigHash(v4)).not.toBe(damageAwareConfigHash(loadDamageAwareConfig("v3", vocabulary)));
  });

  it("v1 and v3 carry none (their bytes and hashes are unchanged)", () => {
    expect(loadDamageAwareConfig("v1", vocabulary).situational).toBeUndefined();
    expect(loadDamageAwareConfig("v3", vocabulary).situational).toBeUndefined();
  });

  it("refuses weights without the engine's target convention, and a half record", () => {
    expect(() => readDamageAwareConfig(sample("reader-invalid", "situational-without-engine-convention"), vocabulary)).toThrow("engine's target convention");
    expect(() => readDamageAwareConfig(sample("invalid", "situational-missing-protect"), vocabulary)).toThrow("invalid DamageAwareConfig");
    expect(() => readDamageAwareConfig(sample("invalid", "situational-fractional-switch"), vocabulary)).toThrow("invalid DamageAwareConfig");
    expect(() => readDamageAwareConfig(sample("invalid", "situational-weight-over-one"), vocabulary)).toThrow("invalid DamageAwareConfig");
  });
});

describe("readDamageAwareConfig", () => {
  it("refuses a document that is not the contract", () => {
    expect(() => readDamageAwareConfig("x", vocabulary)).toThrow("invalid DamageAwareConfig");
    expect(() => readDamageAwareConfig({ ...config, extra: 1 }, vocabulary)).toThrow(DamageAwareConfigError);
  });

  it("refuses a value that is not an integer and one out of range", () => {
    expect(() => readDamageAwareConfig(edited((c) => (c.scoring.ko_weight_ppm = 0.5)), vocabulary)).toThrow("invalid DamageAwareConfig");
    expect(() => readDamageAwareConfig(edited((c) => (c.epsilon_ppm = 1_000_001)), vocabulary)).toThrow("invalid DamageAwareConfig");
  });

  it("refuses an id the team vocabulary does not hold", () => {
    expect(() => readDamageAwareConfig(edited((c) => (c.assumed_set.nature = "grumpy")), vocabulary)).toThrow("nature grumpy");
    expect(() => readDamageAwareConfig(edited((c) => (c.assumed_set.item = { kind: "fixed", item: "notanitem" })), vocabulary)).toThrow("item notanitem");
  });

  it("accepts a fixed item of the vocabulary", () => {
    const item = vocabulary.items[0] as string;
    expect(readDamageAwareConfig(edited((c) => (c.assumed_set.item = { kind: "fixed", item })), vocabulary).assumed_set.item).toEqual({ kind: "fixed", item });
  });

  it("refuses another format and a spread over the format's limit", () => {
    expect(() => readDamageAwareConfig(edited((c) => (c.format_id = "gen9ou")), vocabulary)).toThrow("format_id");
    expect(() => readDamageAwareConfig(edited((c) => (c.assumed_set.stat_points.hp = 255)), vocabulary)).toThrow("over the format's limit");
  });
});

describe("the corpus samples", () => {
  it.each([
    ["unknown-nature", "nature"],
    ["unknown-fixed-item", "item"],
    ["stat-points-over-limit", "limit"],
    ["other-format", "format_id"],
  ])("the reader refuses the reader-invalid sample %s", (name, message) => {
    expect(() => readDamageAwareConfig(sample("reader-invalid", name), vocabulary)).toThrow(message);
  });

  it.each(readdirSync(join(SAMPLES_DIR, "v1", "damage-aware-config", "invalid")).map((f) => f.replace(".json", "")))(
    "the reader refuses the invalid sample %s",
    (name) => {
      expect(() => readDamageAwareConfig(sample("invalid", name), vocabulary)).toThrow("invalid DamageAwareConfig");
    },
  );
});

describe("the v2 record (the belief)", () => {
  const second = loadDamageAwareConfigV2(vocabulary);
  const read = (value: unknown) => readDamageAwareConfigV2(value, vocabulary);

  it("equals the corpus sample, shares v1's weights and names the committed prior and belief config by their hashes", () => {
    // The sample is frozen at the sample engine: it names that engine's prior, the committed record names the active one's (checked below).
    const framed = sample("valid", "v2", "damage-aware-config-2") as { assumed_set: { prior_hash: string } };
    expect({ ...second, assumed_set: { ...second.assumed_set, prior_hash: framed.assumed_set.prior_hash } }).toEqual(framed);
    expect(second.assumed_set.worlds).toBe(8);
    expect({ hp_rounding: second.hp_rounding, scoring: second.scoring, epsilon_ppm: second.epsilon_ppm }).toEqual({ hp_rounding: config.hp_rounding, scoring: config.scoring, epsilon_ppm: config.epsilon_ppm });
    const prior = readUsagePrior(JSON.parse(readFileSync(join(OPPONENT_MODEL_DIR, CLOSED_SHEET_PRIOR_FILE), "utf8")), vocabulary);
    expect(prior.format_id).toBe(second.format_id);
    expect(usagePriorHash(prior)).toBe(second.assumed_set.prior_hash);
    const belief = readBeliefConfig(JSON.parse(readFileSync(join(OPPONENT_MODEL_DIR, "belief.v1.json"), "utf8")), vocabulary);
    expect(beliefConfigHash(belief)).toBe(second.assumed_set.belief_config_hash);
  });

  it("is a new record: its hash is not v1's and v1's bytes are what they were", () => {
    expect(damageAwareConfigHash(second)).not.toBe(damageAwareConfigHash(config));
    expect(damageAwareConfigHash(config)).toBe("5381b64630773f975cee7b28723bd4d1e35fdef153624a667b7239c57530f135");
  });

  it("refuses a document that is not the contract, v1 field rules in its place and another format", () => {
    expect(() => read("x")).toThrow("invalid DamageAwareConfigV2");
    expect(() => read(config)).toThrow(DamageAwareConfigError);
    expect(() => read({ ...second, assumed_set: config.assumed_set })).toThrow("invalid DamageAwareConfigV2");
    expect(() => read({ ...second, format_id: "gen9ou" })).toThrow("format_id");
    expect(() => readDamageAwareConfig(second, vocabulary)).toThrow("invalid DamageAwareConfig");
  });

  it.each(readdirSync(join(SAMPLES_DIR, "v1", "damage-aware-config-2", "invalid")).map((f) => f.replace(".json", "")))("the reader refuses the invalid sample %s", (name) => {
    expect(() => read(sample("invalid", name, "damage-aware-config-2"))).toThrow("invalid DamageAwareConfigV2");
  });

  it("the reader refuses the reader-invalid sample other-format", () => {
    expect(() => read(sample("reader-invalid", "other-format", "damage-aware-config-2"))).toThrow("format_id");
  });
});

describe("the success scaling of damage-aware@v5 (#1344)", () => {
  const v5 = loadDamageAwareConfig("v5", vocabulary);
  it("the committed record is v4 plus the field, and equals the corpus sample", () => {
    const { success_scaling, ...rest } = v5;
    expect(success_scaling).toBe("engine");
    expect(rest).toEqual(loadDamageAwareConfig("v4", vocabulary));
    expect(v5).toEqual(sample("valid", "v5"));
    expect(damageAwareConfigHash(v5)).not.toBe(damageAwareConfigHash(loadDamageAwareConfig("v4", vocabulary)));
  });

  it("v1 to v4 carry none (their bytes and hashes are unchanged)", () => {
    for (const version of ["v1", "v3", "v4"]) expect(loadDamageAwareConfig(version, vocabulary).success_scaling).toBeUndefined();
  });

  it("a record with success scaling but no situational weights is refused by the reader, and an unknown scaling by the schema", () => {
    expect(() => readDamageAwareConfig(sample("reader-invalid", "success-scaling-without-situational"), vocabulary)).toThrow("situational");
    expect(() => readDamageAwareConfig(sample("invalid", "success-scaling-unknown"), vocabulary)).toThrow("invalid DamageAwareConfig");
  });
});

describe("the stall failure cost of damage-aware@v6 (#1380)", () => {
  const v5 = loadDamageAwareConfig("v5", vocabulary);
  const v6 = loadDamageAwareConfig("v6", vocabulary);
  it("the committed record is v5 plus the field, and equals the corpus sample", () => {
    const { stall_failure_cost, ...rest } = v6;
    expect(stall_failure_cost).toBe("threat");
    expect(rest).toEqual(v5);
    expect(v6).toEqual(sample("valid", "v6"));
    expect(damageAwareConfigHash(v6)).not.toBe(damageAwareConfigHash(v5));
  });

  it("v1 to v5 carry none (their bytes and hashes are unchanged)", () => {
    for (const version of ["v1", "v3", "v4", "v5"]) expect(loadDamageAwareConfig(version, vocabulary).stall_failure_cost).toBeUndefined();
  });

  it("a record with the cost but no success scaling is refused by the reader, and an unknown cost by the schema", () => {
    expect(() => readDamageAwareConfig(sample("reader-invalid", "stall-failure-cost-without-success-scaling"), vocabulary)).toThrow("success scaling");
    expect(() => readDamageAwareConfig(sample("invalid", "stall-failure-cost-unknown"), vocabulary)).toThrow("invalid DamageAwareConfig");
  });
});

describe("the stall tie break of damage-aware@v7 (#1392)", () => {
  const v6 = loadDamageAwareConfig("v6", vocabulary);
  const v7 = loadDamageAwareConfig("v7", vocabulary);
  it("the committed record is v6 plus the field, and equals the corpus sample", () => {
    const { stall_tie_break, ...rest } = v7;
    expect(stall_tie_break).toBe("avoid_failing");
    expect(rest).toEqual(v6);
    expect(v7).toEqual(sample("valid", "v7"));
    expect(damageAwareConfigHash(v7)).not.toBe(damageAwareConfigHash(v6));
  });

  it("v1 to v6 carry none (their bytes and hashes are unchanged)", () => {
    for (const version of ["v1", "v3", "v4", "v5", "v6"]) expect(loadDamageAwareConfig(version, vocabulary).stall_tie_break).toBeUndefined();
  });

  it("a record with the tie break but no stall failure cost is refused by the reader, and an unknown tie break by the schema", () => {
    expect(() => readDamageAwareConfig(sample("reader-invalid", "stall-tie-break-without-stall-failure-cost"), vocabulary)).toThrow("stall failure cost");
    expect(() => readDamageAwareConfig(sample("invalid", "stall-tie-break-unknown"), vocabulary)).toThrow("invalid DamageAwareConfig");
  });
});
