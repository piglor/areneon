/* eslint-disable @typescript-eslint/no-explicit-any -- test records are edited by key */
// The declared-change rebind of a candidate feature set across the pin (#1636): a run config that names the hash of the old pin
// is accepted at the new pin only through an approved record that binds this checkout's hash, and its rows then carry the hash
// the run names (so a worker, a checkpoint and a stored example keep one identity).
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createFeatureMemo, FEATURE_SET_OUTCOME, inlineProbe, featureSetHash, featureSetIdentity } from "../src/candidate-features.ts";
import { driveSync } from "../src/probe-batch.ts";
import { playerChannel } from "../src/player-channel.ts";
import type { PokemonSet } from "../src/engine.ts";
import { capture, corpus } from "./damage-aware-support.ts";
import { buildFeatures, buildFeaturesG, configuredSetHash } from "../src/feature-build.ts";
import { computedFeatureSetup, featureSetup, GenerationError } from "../src/league-generation.ts";
import { loadEngine } from "../src/engine.ts";
import { ALLOWED_DIFFERING_FIELDS, approvedFeatureSetRebind, FeatureSetRebindError, featureSetRebindSha256, readFeatureSetRebind, unchangedHash, withoutFields } from "../src/feature-set-rebind.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { readTrainingRunConfig, type TrainingRunConfig } from "../src/training-run-config.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { activeFormatSample } from "../src/active-sample.ts";

const engine = loadEngine();
const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as Record<string, unknown>;
const OLD = "c0ba6961fb75fcca35b5c090cfb46de400bcecf7557b0a1b65f6b1945f489512";
const withSet = (hash: string): TrainingRunConfig => {
  const raw = structuredClone(tiny) as { model: { encoder: { options?: unknown } } };
  raw.model.encoder.options = { candidate_features: { feature_set: FEATURE_SET_OUTCOME, feature_set_hash: hash } };
  return readTrainingRunConfig(raw);
};
const tmp = (): string => mkdtempSync(join(tmpdir(), "fsr-"));
const hex = (c: string): string => c.repeat(64);

const computed = computedFeatureSetup(engine, withSet(OLD)) as NonNullable<ReturnType<typeof computedFeatureSetup>>;
const NEW = computed.found;
const identity = featureSetIdentity(engine, computed.configs, FEATURE_SET_OUTCOME);

/** A record that binds OLD to this checkout's hash, as the verifier writes it (the old pin's values are stand-ins). */
function record(over: Record<string, unknown> = {}): Record<string, any> {
  return {
    schema_version: 1,
    format_id: ACTIVE_FORMAT,
    feature_set: FEATURE_SET_OUTCOME,
    old: { showdown_commit: "1".repeat(40), engine_data_hash: hex("1"), feature_set_hash: OLD },
    new: { showdown_commit: engine.commit, engine_data_hash: hex("2"), feature_set_hash: NEW },
    identity: { differing_fields: [...ALLOWED_DIFFERING_FIELDS], unchanged_hash: unchangedHash(identity, [...ALLOWED_DIFFERING_FIELDS]) },
    verification: {
      corpus: [{ id: "random", decisions: 10, differing: 0 }],
      corpus_digest: hex("c"),
      decisions: 10,
      differing: 0,
      differing_share_ppm: 0,
      differences: [],
      differences_digest: hex("d"),
      negative_control: { tampered: 1, tampered_caught: 1 },
    },
    ...over,
  };
}
const approve = (r: Record<string, any>, over: Record<string, unknown> = {}): Record<string, any> => ({ ...r, approval: { journal: 7, record_sha256: featureSetRebindSha256(r), ...over } });
function dirWith(...records: Record<string, any>[]): string {
  const dir = tmp();
  // One file per record; the stem names the hashes (here the same two), so a suffix keeps them apart.
  records.forEach((r, i) => writeFileSync(join(dir, `feature-set-rebind-${OLD.slice(0, 12)}-${NEW.slice(0, 12)}${i === 0 ? "" : `-${i}`}.json`), `${JSON.stringify(r)}\n`));
  return dir;
}
const query = { feature_set: FEATURE_SET_OUTCOME, named_hash: OLD, found_hash: NEW, engine_commit: engine.commit, identity };

describe("the record's structure", () => {
  it("reads a well formed record and refuses an unknown field, a bad hash, a field that may not differ, and a count that does not add up", () => {
    expect(readFeatureSetRebind(record()).feature_set).toBe(FEATURE_SET_OUTCOME);
    const bad: Record<string, unknown>[] = [
      { note: "x" },
      { schema_version: 2 },
      { old: { showdown_commit: "1".repeat(40), engine_data_hash: hex("1"), feature_set_hash: "abc" } },
      { old: { showdown_commit: "1".repeat(40), engine_data_hash: hex("1"), feature_set_hash: OLD, note: 1 } },
      { identity: { differing_fields: ["mechanics_config_hash"], unchanged_hash: hex("3") } },
      { identity: { differing_fields: [], unchanged_hash: hex("3") } },
      { identity: { differing_fields: ["history_facts_sha256", "history_facts_format"], unchanged_hash: hex("3") } },
      { approval: { journal: 0, record_sha256: hex("0") } },
    ];
    for (const over of bad) expect(() => readFeatureSetRebind(record(over)), JSON.stringify(over)).toThrow(FeatureSetRebindError);
    const moreDifferences = record();
    moreDifferences.verification.differing = 1;
    expect(() => readFeatureSetRebind(moreDifferences)).toThrow(FeatureSetRebindError);
    expect(() => readFeatureSetRebind(null)).toThrow(FeatureSetRebindError);
  });

  it("binds the approval to the content without the approval, and the unchanged hash to the identity without the differing fields", () => {
    const r = record();
    expect(featureSetRebindSha256(approve(r))).toBe(featureSetRebindSha256(r));
    expect(featureSetRebindSha256({ ...r, format_id: "x" })).not.toBe(featureSetRebindSha256(r));
    const stripped = withoutFields(identity as never, ["version_manifest.showdown_commit", "history_facts_format"]) as Record<string, any>;
    expect("showdown_commit" in stripped.version_manifest).toBe(false);
    expect("history_facts_format" in stripped).toBe(false);
    expect(unchangedHash(identity, ["history_facts_format"])).not.toBe(unchangedHash(identity, ["history_facts_sha256"]));
  });
});

describe("the gate", () => {
  it("accepts the old hash only through an approved record that names both hashes, this pin and this identity", () => {
    expect(approvedFeatureSetRebind(dirWith(approve(record())), query).record.new.feature_set_hash).toBe(NEW);
  });
  it("refuses with no record, an unapproved one, an edited one, and one for other hashes, another pin or another identity", () => {
    const refuses = (dir: string, text: string): void => expect(() => approvedFeatureSetRebind(dir, query)).toThrow(new RegExp(text));
    refuses(tmp(), "no approved");
    refuses(dirWith(record()), "carries no approval");
    refuses(dirWith(approve(record(), { record_sha256: hex("0") })), "approval names other content");
    refuses(dirWith(approve(record({ format_id: "other" }), { record_sha256: hex("0") })), "approval names other content");
    refuses(dirWith(approve(record({ old: { showdown_commit: "1".repeat(40), engine_data_hash: hex("1"), feature_set_hash: hex("9") } }))), "no approved");
    refuses(dirWith(approve(record({ new: { showdown_commit: "3".repeat(40), engine_data_hash: hex("2"), feature_set_hash: NEW } }))), "no approved");
    refuses(dirWith(approve(record({ identity: { differing_fields: [...ALLOWED_DIFFERING_FIELDS], unchanged_hash: hex("3") } }))), "unchanged part");
    refuses(dirWith(approve(record({ verification: { ...record().verification, differing: 1, differing_share_ppm: 100000, corpus: [{ id: "random", decisions: 10, differing: 1 }] } }))), "counts do not add up");
  });
  it("names a record that does not read (a rule, not a path) and goes on to the others", () => {
    const dir = dirWith(approve(record()));
    writeFileSync(join(dir, `feature-set-rebind-${"a".repeat(12)}-${"b".repeat(12)}.json`), "{not json");
    expect(approvedFeatureSetRebind(dir, query).record.old.feature_set_hash).toBe(OLD);
    const only = tmp();
    writeFileSync(join(only, `feature-set-rebind-${"a".repeat(12)}-${"b".repeat(12)}.json`), "{not json");
    expect(() => approvedFeatureSetRebind(only, query)).toThrow(/unreadable/);
  });
});

describe("featureSetup at the new pin", () => {
  it("refuses the old hash with no approved record and says what it computes", () => {
    expect(() => featureSetup(engine, withSet(OLD), undefined, undefined, tmp())).toThrow(GenerationError);
    expect(() => featureSetup(engine, withSet(OLD), undefined, undefined, tmp())).toThrow(/which this checkout computes as [0-9a-f]{64}/);
    expect(() => featureSetup(engine, withSet(OLD), undefined, undefined, dirWith(record()))).toThrow(/rebind record carries no approval/);
  });
  it("accepts it through the committed record, which the owner approved (journal 24261)", () => {
    const setup = featureSetup(engine, withSet(OLD)) as NonNullable<ReturnType<typeof featureSetup>>;
    expect(setup.statement).toEqual({ feature_set: FEATURE_SET_OUTCOME, feature_set_hash: OLD });
    expect(setup.configs.rebound).toEqual({ from: NEW, to: OLD });
  });
  it("accepts it through an approved record: the statement is the hash the run names and the rows carry it", () => {
    const setup = featureSetup(engine, withSet(OLD), undefined, undefined, dirWith(approve(record()))) as NonNullable<ReturnType<typeof featureSetup>>;
    expect(setup.statement).toEqual({ feature_set: FEATURE_SET_OUTCOME, feature_set_hash: OLD });
    expect(setup.configs.rebound).toEqual({ from: NEW, to: OLD });
    expect(featureSetHash(featureSetIdentity(engine, setup.configs, FEATURE_SET_OUTCOME))).toBe(NEW);
  });
  it("relabels the rows of the dispatch, the inline build and the batched one, and only the label", async () => {
    const setup = featureSetup(engine, withSet(OLD), undefined, undefined, dirWith(approve(record()))) as NonNullable<ReturnType<typeof featureSetup>>;
    const plain = { ...setup.configs };
    delete plain.rebound;
    const decisions = (await capture(corpus[0] as never)).filter((c) => c.request.phase === "move" && (c.request.legal?.choices.length ?? 0) >= 2).slice(0, 3);
    expect(decisions.length).toBeGreaterThan(0);
    for (const c of decisions) {
      const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: c.context.player, lines: c.context.channel });
      const legal = c.request.legal as NonNullable<typeof c.request.legal>;
      const candidates = [...legal.choices, ...legal.pending].map((choice) => ({ choice, pending: legal.pending.includes(choice) }));
      const team = c.context.team as PokemonSet[];
      const own = buildFeatures(engine, plain, channel, team, candidates, createFeatureMemo(), FEATURE_SET_OUTCOME);
      const relabelled = buildFeatures(engine, setup.configs, channel, team, candidates, createFeatureMemo(), FEATURE_SET_OUTCOME);
      expect(own.feature_set_hash).toBe(NEW);
      expect(relabelled.feature_set_hash).toBe(OLD);
      expect({ ...relabelled, feature_set_hash: NEW }).toEqual(own);
      expect(driveSync(buildFeaturesG(engine, setup.configs, channel, team, candidates, createFeatureMemo(), FEATURE_SET_OUTCOME), inlineProbe(engine, setup.configs).run)).toEqual(relabelled);
    }
  }, 120_000);
  it("refuses a rebind for a hash that is neither the named one nor this checkout's, and never relaxes a wrong hash", () => {
    expect(() => featureSetup(engine, withSet(hex("9")), undefined, undefined, dirWith(approve(record())))).toThrow(/which this checkout computes as/);
  });
});

describe("every malformation of a record is refused by name", () => {
  const cases: [string, (r: Record<string, any>) => unknown, RegExp][] = [
    ["not an object", () => [], /not an object/],
    ["another schema version", (r) => ({ ...r, schema_version: 2 }), /schema version 1/],
    ["no format", (r) => ({ ...r, format_id: 1 }), /no format or feature set/],
    ["a side with another shape", (r) => ({ ...r, old: { showdown_commit: r.old.showdown_commit } }), /exactly the pin's fields/],
    ["a side with a bad commit", (r) => ({ ...r, new: { ...r.new, showdown_commit: "xyz" } }), /not a commit/],
    ["a side with a bad hash", (r) => ({ ...r, new: { ...r.new, engine_data_hash: "xyz" } }), /not a SHA-256/],
    ["an identity binding of another shape", (r) => ({ ...r, identity: { ...r.identity, extra: 1 } }), /identity binding is malformed/],
    ["differing fields unsorted or repeated", (r) => ({ ...r, identity: { ...r.identity, differing_fields: ["history_facts_sha256", "history_facts_format"] } }), /may change/],
    ["no differing field", (r) => ({ ...r, identity: { ...r.identity, differing_fields: [] } }), /may change/],
    ["a verification of another shape", (r) => ({ ...r, verification: { ...r.verification, corpus: "x" } }), /verification is malformed/],
    ["no corpus", (r) => ({ ...r, verification: { ...r.verification, corpus: [], decisions: 0 } }), /verifies no corpus/],
    ["a corpus entry of another shape", (r) => ({ ...r, verification: { ...r.verification, corpus: [{ id: "x" }] } }), /corpus is malformed/],
    ["another share", (r) => ({ ...r, verification: { ...r.verification, differing_share_ppm: 5 } }), /another share/],
    ["a declared difference of another shape", (r) => ({ ...r, verification: { ...r.verification, corpus: [{ id: "random", decisions: 10, differing: 1 }], differing: 1, differing_share_ppm: 100000, differences: [{ decision: "x" }] } }), /declared difference is malformed/],
    ["a negative control that missed", (r) => ({ ...r, verification: { ...r.verification, negative_control: { tampered: 2, tampered_caught: 1 } } }), /negative control/],
    ["a malformed approval", (r) => ({ ...r, approval: { journal: 0, record_sha256: "x" } }), /approval is malformed/],
  ];
  for (const [name, mutate, rule] of cases) it(`refuses ${name}`, () => expect(() => readFeatureSetRebind(mutate(record()))).toThrow(rule));
  it("refuses a record that changes neither the pin nor the history facts, and one that does not declare every difference", () => {
    const same = approve(record({ old: { ...record().old, showdown_commit: engine.commit } , identity: { differing_fields: ["version_manifest.showdown_commit"], unchanged_hash: unchangedHash(identity, ["version_manifest.showdown_commit"]) } }));
    expect(() => approvedFeatureSetRebind(dirWith(same), { feature_set: FEATURE_SET_OUTCOME, named_hash: OLD, found_hash: NEW, engine_commit: engine.commit, identity })).toThrow(/neither the pin nor the history facts/);
  });
  it("reports an unreadable record by rule and a missing directory", () => {
    const dir = tmp();
    writeFileSync(join(dir, `feature-set-rebind-${OLD.slice(0, 12)}-${NEW.slice(0, 12)}.json`), "{");
    const q = { feature_set: FEATURE_SET_OUTCOME, named_hash: OLD, found_hash: NEW, engine_commit: engine.commit, identity };
    expect(() => approvedFeatureSetRebind(dir, q)).toThrow(/unreadable/);
    expect(() => approvedFeatureSetRebind(join(dir, "none"), q)).toThrow(/no rebind records/);
  });
});

describe("configuredSetHash under a rebind", () => {
  it("is the hash the run names for a rebound config and the computed one otherwise, so every comparison to the stated hash holds", () => {
    const rebound = computedFeatureSetup(engine, withSet(OLD)) as NonNullable<ReturnType<typeof computedFeatureSetup>>;
    expect(configuredSetHash(engine, rebound.configs)).toBe(NEW);
    expect(configuredSetHash(engine, { ...rebound.configs, rebound: { from: NEW, to: OLD } })).toBe(OLD);
    expect(configuredSetHash(engine, { ...rebound.configs, rebound: { from: hex("9"), to: OLD } })).toBe(NEW);
  });
});
