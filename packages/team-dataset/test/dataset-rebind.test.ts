import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { recordHash, teamVocabularyHash } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { collectPinFacts, compareFacts, type PinFacts, rebindFileName, teamFact } from "../src/dataset-rebind-verify.ts";
import { approvedRebinds, REBIND_DIR, REBIND_FILE, type DatasetRebind, DatasetRebindError, readDatasetRebind, rebindSha256 } from "../src/dataset-rebind.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { datasetHash, DatasetReadError, HASHES_FILE, MANIFEST_FILE, readDataset, type VerifiedDataset } from "../src/dataset-reader.ts";
import { DATASETS_DIR, loadFixtureInputs } from "../src/fixtures.ts";
import { engine, FORMAT, format, labelSet } from "./support.ts";
import { vocabularyUnchangedHash } from "../src/dataset-rebind.ts";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Json = any;
const OLD = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";
const inputs = loadFixtureInputs(engine, FORMAT);
const SOURCE = join(DATASETS_DIR(FORMAT), "fixtures-v1");
const scratch = mkdtempSync(join(tmpdir(), "dataset-rebind-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const oldManifest = { ...format.manifest, showdown_commit: OLD };
/** The vocabulary of the old pin: the pin's own, with the two fields that name the engine moved. */
const oldVocabulary = { ...inputs.vocabulary, showdown_commit: OLD, engine_data_hash: "a".repeat(64) };
const json = (path: string): Json => JSON.parse(readFileSync(path, "utf8"));

let n = 0;
/** The committed dataset as if it had been generated under the old pin: its manifest names the old commit. */
const generatedUnderOld = ((): string => {
  const dir = join(scratch, `old${n++}`);
  cpSync(SOURCE, dir, { recursive: true });
  const manifest = json(join(dir, MANIFEST_FILE));
  manifest.generator.manifest = oldManifest;
  manifest.generator.vocabulary_hash = teamVocabularyHash(oldVocabulary);
  writeFileSync(join(dir, MANIFEST_FILE), `${JSON.stringify(manifest, null, 2)}\n`);
  const hashes = json(join(dir, HASHES_FILE));
  hashes.manifest_hash = recordHash(json(join(dir, MANIFEST_FILE)));
  writeFileSync(join(dir, HASHES_FILE), `${JSON.stringify(hashes, null, 2)}\n`);
  return dir;
})();
const verified = readDataset(SOURCE, inputs);
const OLD_DATASET_HASH = datasetHash({ ...verified, manifest: json(join(generatedUnderOld, MANIFEST_FILE)) } as VerifiedDataset);

// The facts under the pinned engine, collected once (the vocabulary export is the slow part); each caller gets copies.
const collected = collectPinFacts(engine, generatedUnderOld, FORMAT, labelSet);
const pins = (): { old: PinFacts; next: PinFacts } => {
  const next = structuredClone(collected);
  const old: PinFacts = { ...structuredClone(collected), pin: OLD, format_manifest: oldManifest, vocabulary: structuredClone(oldVocabulary) };
  return { old, next };
};
const body = (): DatasetRebind => {
  const { old, next } = pins();
  return compareFacts(old, next);
};
const approved = (record: DatasetRebind, patch: (r: Json) => void = () => {}): DatasetRebind => {
  const copy = structuredClone(record) as Json;
  patch(copy);
  return { ...copy, approval: { journal: 24200, record_sha256: rebindSha256(copy) } };
};
/** A directory of rebind records. */
function dirWith(...records: unknown[]): string {
  const dir = join(scratch, `records${n++}`);
  mkdirSync(dir);
  records.forEach((r, i) => writeFileSync(join(dir, `dataset-rebind-${"0".repeat(11)}${i}-${OLD.slice(0, 8)}-${format.manifest.showdown_commit.slice(0, 8)}.json`), `${JSON.stringify(r)}\n`));
  return dir;
}
const read = (rebindDir: string, dir = generatedUnderOld): string => {
  try {
    readDataset(dir, { ...inputs, rebindDir });
  } catch (error) {
    expect(error).toBeInstanceOf(DatasetReadError);
    return (error as Error).message;
  }
  return "";
};

describe("the reader gate", () => {
  it("has a dataset the plain reader refuses: another version manifest, no record", () => {
    expect(OLD_DATASET_HASH).not.toBe(datasetHash(verified));
    expect(read(dirWith())).toMatch(/another version manifest than the pinned engine's, and no approved rebind record binds it \(no rebind records\)/);
  });

  it("accepts it through an approved record that names the dataset and both manifests", () => {
    const record = body();
    expect(record.dataset_hash).toBe(OLD_DATASET_HASH);
    const dataset = readDataset(generatedUnderOld, { ...inputs, rebindDir: dirWith(approved(record)) });
    expect(datasetHash(dataset)).toBe(OLD_DATASET_HASH);
  });

  it("reads a dataset generated under another pin end to end: its manifest names the old vocabulary hash, the record binds it", () => {
    const record = approved(body());
    expect(json(join(generatedUnderOld, MANIFEST_FILE)).generator.vocabulary_hash).toBe(record.vocabulary.old_hash);
    expect(record.vocabulary.old_hash).not.toBe(teamVocabularyHash(inputs.vocabulary));
    expect(record.vocabulary).toMatchObject({ new_hash: teamVocabularyHash(inputs.vocabulary), unchanged_hash: vocabularyUnchangedHash(inputs.vocabulary), differing_fields: ["engine_data_hash", "showdown_commit"] });
    // The record without the vocabulary binding would leave the old hash unnamed: every field of it is needed.
    for (const field of ["old_hash", "new_hash", "unchanged_hash", "new_engine_data_hash"] as const) {
      const other = approved(record, (r) => (r.vocabulary[field] = "9".repeat(64)));
      expect(read(dirWith(other))).toMatch(/vocabulary_hash is not the hash of the given vocabulary, and no approved rebind record names both vocabulary hashes/);
    }
    expect(datasetHash(readDataset(generatedUnderOld, { ...inputs, rebindDir: dirWith(record) }))).toBe(OLD_DATASET_HASH);
  });

  it("hashes it through the CLI's path (verifiedDatasetHash) with the approved record's directory, and not without", () => {
    expect(verifiedDatasetHash(engine, generatedUnderOld, FORMAT, dirWith(approved(body())))).toBe(OLD_DATASET_HASH);
    expect(() => verifiedDatasetHash(engine, generatedUnderOld, FORMAT, dirWith(body()))).toThrow(/carries no approval/);
    expect(verifiedDatasetHash(engine, SOURCE, FORMAT)).toBe(datasetHash(verified));
  });

  it("refuses a vocabulary hash that differs without any rebind at the pin's own manifest", () => {
    const dir = join(scratch, `own${n++}`);
    cpSync(SOURCE, dir, { recursive: true });
    const manifest = json(join(dir, MANIFEST_FILE));
    manifest.generator.vocabulary_hash = "9".repeat(64);
    writeFileSync(join(dir, MANIFEST_FILE), `${JSON.stringify(manifest, null, 2)}\n`);
    expect(read(dirWith(approved(body())), dir)).toMatch(/^[^,]*vocabulary_hash is not the hash of the given vocabulary$/);
  });

  it("still accepts a dataset of the pin's own manifest without any record", () => {
    expect(datasetHash(readDataset(SOURCE, { ...inputs, rebindDir: dirWith() }))).toBe(datasetHash(verified));
  });

  it("refuses an unapproved record", () => {
    expect(read(dirWith(body()))).toMatch(/carries no approval/);
  });

  it("refuses a tampered record: the approval names other content", () => {
    const record = approved(body());
    const tampered = structuredClone(record) as Json;
    tampered.verification.digest = "f".repeat(64);
    expect(read(dirWith(tampered))).toMatch(/approval names other content/);
  });

  it("refuses an approved record of another dataset", () => {
    const other = approved(body(), (r) => (r.dataset_hash = "1".repeat(64)));
    expect(read(dirWith(other))).toMatch(/no approved rebind record names this dataset/);
    const another = approved(body(), (r) => (r.dataset_id = "other-v1"));
    expect(read(dirWith(another))).toMatch(/no approved rebind record names this dataset/);
  });

  it("refuses a record whose manifests are not the dataset's and the pin's", () => {
    const wrongOld = approved(body(), (r) => (r.old_version_manifest.showdown_commit = "a".repeat(40)));
    expect(read(dirWith(wrongOld))).toMatch(/no approved rebind record binds it/);
    const wrongNew = approved(body(), (r) => (r.new_version_manifest.showdown_commit = "b".repeat(40)));
    expect(read(dirWith(wrongNew))).toMatch(/no approved rebind record binds it/);
  });

  it("refuses a record that leaves a differing team undeclared, and one that is malformed or unreadable", () => {
    const hidden = approved(body(), (r) => (r.verification.splits[0].differing = 1));
    expect(read(dirWith(hidden))).toMatch(/does not declare every differing team/);
    expect(read(dirWith({ schema_version: 1 }))).toMatch(/names no format or dataset/);
    const dir = dirWith();
    writeFileSync(join(dir, `dataset-rebind-${"0".repeat(12)}-${OLD.slice(0, 8)}-${format.manifest.showdown_commit.slice(0, 8)}.json`), "{");
    expect(read(dir)).toMatch(/unreadable/);
    expect(read(join(scratch, "no-such-dir"))).toMatch(/no rebind records/);
  });

  it("refuses a record whose manifests differ in more than the Showdown commit, or not in the commit at all", () => {
    const rules = approved(body(), (r) => (r.old_version_manifest.ruleset_hash = "9".repeat(64)));
    expect(approvedRebinds(dirWith(rules), rules.old_version_manifest, rules.new_version_manifest).reasons.join()).toMatch(/more than the Showdown commit/);
    const same = approved(body(), (r) => (r.old_version_manifest = structuredClone(r.new_version_manifest)));
    expect(approvedRebinds(dirWith(same), same.old_version_manifest, same.new_version_manifest).reasons.join()).toMatch(/more than the Showdown commit/);
  });

  it("refuses a record whose vocabulary binding does not move with the pin", () => {
    const same = approved(body(), (r) => (r.vocabulary.new_hash = r.vocabulary.old_hash));
    expect(read(dirWith(same))).toMatch(/vocabulary binding does not move with the pin/);
    const unmoved = approved(body(), (r) => (r.vocabulary.new_engine_data_hash = r.vocabulary.old_engine_data_hash));
    expect(read(dirWith(unmoved))).toMatch(/vocabulary binding does not move with the pin/);
    const engineOnly = approved(body(), (r) => (r.vocabulary.differing_fields = ["engine_data_hash"]));
    expect(read(dirWith(engineOnly))).toMatch(/vocabulary binding does not move with the pin/);
  });

  it("refuses a record that claims less than a complete verification or other split sizes", () => {
    const partial = approved(body(), (r) => (r.verification.splits[0].valid -= 1));
    expect(read(dirWith(partial))).toMatch(/complete verification/);
    const missing = approved(body(), (r) => r.verification.splits.pop());
    expect(read(dirWith(missing))).toMatch(/complete verification|no approved rebind record names this dataset/);
    const duplicated = approved(body(), (r) => r.verification.splits.push(structuredClone(r.verification.splits[0])));
    expect(read(dirWith(duplicated))).toMatch(/complete verification/);
    const uncaught = approved(body(), (r) => (r.verification.negative_control.illegal_caught = 1));
    expect(read(dirWith(uncaught))).toMatch(/complete verification/);
    const sizes = approved(body(), (r) => {
      const s = r.verification.splits[0];
      Object.assign(s, { teams: s.teams + 1, round_trip: s.teams + 1, valid: s.teams + 1, team_hash: s.teams + 1, canonical_team_hash: s.teams + 1, labels: s.teams + 1, record_set: s.teams + 1 });
    });
    expect(read(dirWith(sizes))).toMatch(/no approved rebind record names this dataset/);
  });

  it("does not let a record relax the teams: a team the pinned engine refuses still refuses", () => {
    const record = approved(body());
    const dir = join(scratch, `bad${n++}`);
    cpSync(generatedUnderOld, dir, { recursive: true });
    const file = join(dir, "teams-dev.jsonl");
    const rows = readFileSync(file, "utf8").split("\n").filter((l) => l !== "");
    const first = JSON.parse(rows[0] as string);
    first.team_hash = recordHash("x");
    rows[0] = JSON.stringify(first);
    writeFileSync(file, rows.map((r) => `${r}\n`).join(""));
    expect(read(dirWith(record), dir)).toMatch(/dev/);
  });
});

describe("the record", () => {
  it("is hashed without its approval", () => {
    const record = body();
    expect(rebindSha256(record)).toBe(rebindSha256({ ...record, approval: { journal: 1, record_sha256: "0".repeat(64) } }));
    expect(rebindSha256(record)).not.toBe(rebindSha256({ ...record, dataset_id: "x" }));
  });

  it("is named by the dataset, the old pin and the new pin", () => {
    expect(rebindFileName(body())).toBe(`dataset-rebind-${OLD_DATASET_HASH.slice(0, 12)}-${OLD.slice(0, 8)}-${format.manifest.showdown_commit.slice(0, 8)}.json`);
  });

  const mutations: [string, (r: Json) => void, RegExp][] = [
    ["a non-object", () => {}, /not an object/],
    ["an unknown field", (r) => (r.note = "x"), /unknown field note/],
    ["another schema version", (r) => (r.schema_version = 2), /not schema version 1/],
    ["a bad dataset hash", (r) => (r.dataset_hash = "abc"), /not a SHA-256/],
    ["a manifest that is not an object", (r) => (r.old_version_manifest = 1), /old_version_manifest is not an object/],
    ["a manifest with another shape", (r) => delete r.new_version_manifest.regulation, /exactly the version manifest's fields/],
    ["a manifest field that is not text", (r) => (r.new_version_manifest.regulation = 1), /non-string field/],
    ["a missing vocabulary binding", (r) => delete r.vocabulary, /vocabulary binding is malformed/],
    ["a vocabulary binding with another shape", (r) => (r.vocabulary.note = "x"), /vocabulary binding is malformed/],
    ["a vocabulary hash that is not one", (r) => (r.vocabulary.unchanged_hash = "abc"), /unchanged_hash is not a SHA-256/],
    ["a vocabulary difference in the roster", (r) => (r.vocabulary.differing_fields = ["roster"]), /not engine-bound fields/],
    ["no vocabulary difference", (r) => (r.vocabulary.differing_fields = []), /not engine-bound fields/],
    ["a malformed verification", (r) => delete r.verification.digest, /verification is malformed/],
    ["a split that is not one", (r) => (r.verification.splits[0].split = "test"), /split is malformed/],
    ["a fractional count", (r) => (r.verification.splits[0].teams = 1.5), /teams is not a count/],
    ["a malformed difference", (r) => (r.verification.differences = [{ index: -1 }]), /difference is malformed/],
    ["a zero approval", (r) => (r.approval = { journal: 0, record_sha256: "0".repeat(64) }), /approval is malformed/],
  ];
  it.each(mutations)("refuses %s", (name, change, message) => {
    if (name === "a non-object") return expect(() => readDatasetRebind([])).toThrow(message);
    const copy = structuredClone(body()) as Json;
    change(copy);
    expect(() => readDatasetRebind(copy)).toThrow(message);
    return undefined;
  });

  it("is read when well formed, with or without an approval", () => {
    expect(readDatasetRebind(body())).toEqual(body());
    expect(readDatasetRebind(approved(body())).approval?.journal).toBe(24200);
  });
});

describe("the committed records", () => {
  const files = readdirSync(REBIND_DIR).filter((n) => REBIND_FILE.test(n));
  it("holds the train-v1 rebind", () => {
    expect(files).toContain("dataset-rebind-40016f7f1036-7244fe8e-27c735b6.json");
  });
  it.each(files)("%s is well formed, named by its content, clean, and approved only for exactly this content", (file) => {
    const record = readDatasetRebind(json(join(REBIND_DIR, file)));
    expect(file).toBe(rebindFileName(record));
    expect(record.verification.differences).toEqual([]);
    expect(record.vocabulary.differing_fields).toEqual(["engine_data_hash", "showdown_commit"]);
    expect(record.vocabulary.old_hash).not.toBe(record.vocabulary.new_hash);
    for (const s of record.verification.splits) {
      expect(s).toMatchObject({ round_trip: s.teams, valid: s.teams, team_hash: s.teams, canonical_team_hash: s.teams, labels: s.teams, record_set: s.teams, differing: 0 });
    }
    expect(record.verification.negative_control).toEqual({ tampered: 2, tampered_caught: 2, illegal: 2, illegal_caught: 2 });
    if (record.approval !== undefined) expect(record.approval.record_sha256).toBe(rebindSha256(record));
  });
});

describe("the verifier", () => {
  it("re-reads every team: all clean, and the negative control is caught", () => {
    const { next } = pins();
    expect(next.dataset_hash).toBe(OLD_DATASET_HASH);
    expect(next.negative_control).toEqual({ tampered: 2, tampered_caught: 2, illegal: 2, illegal_caught: 2 });
    expect(Object.keys(next.splits)).toEqual(["dev", "validation"]);
    for (const facts of Object.values(next.splits)) {
      for (const fact of facts ?? []) expect(fact).toMatchObject({ jcs: 1, round_trip: 1, valid: 1, hashes: 1, record: 1, labels: 1 });
    }
  });

  it("proves two pins identical: counts per split, nothing differing, a digest", () => {
    const record = body();
    expect(record.verification.differences).toEqual([]);
    for (const s of record.verification.splits) {
      expect(s).toMatchObject({ round_trip: s.teams, valid: s.teams, team_hash: s.teams, canonical_team_hash: s.teams, labels: s.teams, record_set: s.teams, differing: 0 });
    }
    expect(record.verification.digest).toMatch(/^[0-9a-f]{64}$/);
    expect(compareFacts(pins().old, pins().next, { datasetHash: OLD_DATASET_HASH })).toEqual(record);
  });

  it("flags a team that is not clean, an invalid one and an unreadable line", () => {
    const line = readFileSync(join(SOURCE, "teams-dev.jsonl"), "utf8").split("\n")[0] as string;
    const record = JSON.parse(line);
    const fact = (value: string) => teamFact(engine, format, labelSet, value);
    expect(fact(line)).toMatchObject({ record: 1, valid: 1 });
    expect(fact(`${line} `).jcs).toBe(0);
    expect(fact(JSON.stringify({ ...record, team_hash: "0".repeat(64) }))).toMatchObject({ hashes: 0, record: 0 });
    expect(fact(JSON.stringify({ ...record, labels: [] })).labels).toBe(0);
    expect(fact(JSON.stringify({ ...record, paste: "not a team" }))).toMatchObject({ valid: 0, record: 0 });
    expect(fact("{").record_hash).toBe("");
  });

  it("fails on a difference unless it is declared", () => {
    const { old, next } = pins();
    const dev = (next.splits.dev ?? []) as { export_sha256: string }[];
    (dev[1] as { export_sha256: string }).export_sha256 = "e".repeat(64);
    expect(() => compareFacts(old, next)).toThrow(/1 team\(s\) read differently/);
    const record = compareFacts(old, next, { declareDifferences: true });
    expect(record.verification.differences).toEqual([{ split: "dev", index: 1, fields: ["export_sha256"] }]);
    expect(record.verification.splits[0]?.differing).toBe(1);
    expect(approvedRebinds(dirWith(approved(record)), oldManifest, format.manifest).records).toHaveLength(1);
  });

  it("fails on a team that is not clean at a pin, even when both pins agree", () => {
    const { old, next } = pins();
    for (const facts of [old, next]) ((facts.splits.dev ?? [])[0] as { valid: number }).valid = 0;
    expect(() => compareFacts(old, next)).toThrow(/valid holds for/);
  });

  it("fails on a team that is not canonical or not accepted by the record reader", () => {
    const { old, next } = pins();
    for (const facts of [old, next]) ((facts.splits.dev ?? [])[0] as { jcs: number }).jcs = 0;
    expect(() => compareFacts(old, next)).toThrow(/canonical form/);
  });

  it("fails when the negative control is not fully caught or differs", () => {
    const missed = pins();
    missed.next.negative_control.illegal_caught = 1;
    expect(() => compareFacts(missed.old, missed.next)).toThrow(/negative control is not fully caught under the new pin/);
    const none = pins();
    none.old.negative_control = { tampered: 0, tampered_caught: 0, illegal: 0, illegal_caught: 0 };
    expect(() => compareFacts(none.old, none.next)).toThrow(/not fully caught under the old pin/);
    const differs = pins();
    differs.next.negative_control = { tampered: 3, tampered_caught: 3, illegal: 2, illegal_caught: 2 };
    expect(() => compareFacts(differs.old, differs.next)).toThrow(/control differs/);
  });

  it("proves the two vocabularies differ only in the engine-bound fields, and records both hashes", () => {
    const { old, next } = pins();
    const record = compareFacts(old, next);
    expect(record.vocabulary).toEqual({
      old_hash: teamVocabularyHash(oldVocabulary),
      new_hash: teamVocabularyHash(next.vocabulary),
      old_engine_data_hash: "a".repeat(64),
      new_engine_data_hash: next.vocabulary.engine_data_hash,
      differing_fields: ["engine_data_hash", "showdown_commit"],
      unchanged_hash: vocabularyUnchangedHash(next.vocabulary),
    });
  });

  it("refuses vocabularies that differ in more than the engine-bound fields (negative control: a changed roster entry)", () => {
    const refuse = (change: (v: Json) => void): void => {
      const { old, next } = pins();
      change(old.vocabulary);
      // The dataset was drawn from that (changed) vocabulary, so only the vocabulary comparison can refuse it.
      old.dataset_vocabulary_hash = teamVocabularyHash(old.vocabulary);
      next.dataset_vocabulary_hash = old.dataset_vocabulary_hash;
      expect(() => compareFacts(old, next)).toThrow(/differ in more than the engine-bound fields: /);
    };
    refuse((v) => (v.roster[0].id = "zzzzzz"));
    refuse((v) => v.roster[0].moves.push("zzzzzz"));
    refuse((v) => (v.roster[0].abilities = ["zzzzzz"]));
    refuse((v) => (v.roster[0].required_item = "zzzzzz"));
    refuse((v) => v.items.push("zzzzzz"));
    refuse((v) => v.natures.pop());
    refuse((v) => (v.rules.ev_limit += 1));
    refuse((v) => (v.mod = "other"));
  });

  it("refuses vocabulary facts that do not belong to the dataset or the pins", () => {
    const run = (change: (p: { old: PinFacts; next: PinFacts }) => void): string => {
      const p = pins();
      change(p);
      try {
        compareFacts(p.old, p.next);
      } catch (error) {
        expect(error).toBeInstanceOf(DatasetRebindError);
        return (error as Error).message;
      }
      return "";
    };
    expect(run((p) => (p.old.dataset_vocabulary_hash = "1".repeat(64)))).toMatch(/not the one the dataset's manifest names/);
    expect(run((p) => (p.old.vocabulary.showdown_commit = "c".repeat(40)))).toMatch(/not the one the dataset's manifest names|another commit than its engine/);
    expect(run((p) => (p.next.vocabulary.showdown_commit = "c".repeat(40)))).toMatch(/names another commit than its engine/);
    expect(run((p) => (p.next.dataset_vocabulary_hash = "1".repeat(64)))).toMatch(/different dataset manifests/);
  });

  it("fails when the facts do not belong together", () => {
    const run = (change: (p: { old: PinFacts; next: PinFacts }) => void, options = {}): string => {
      const p = pins();
      change(p);
      try {
        compareFacts(p.old, p.next, options);
      } catch (error) {
        expect(error).toBeInstanceOf(DatasetRebindError);
        return (error as Error).message;
      }
      return "";
    };
    expect(run((p) => (p.next.dataset_hash = "1".repeat(64)))).toMatch(/different datasets/);
    expect(run(() => {}, { datasetHash: "1".repeat(64) })).toMatch(/not the expected one/);
    expect(run((p) => (p.old.format_manifest = { ...p.old.format_manifest, ruleset_hash: "x" }))).toMatch(/not the one the dataset names/);
    expect(run((p) => (p.next.pin = OLD))).toMatch(/another commit than its engine/);
    expect(run((p) => (p.old.dataset_manifest = { ...oldManifest, ruleset_hash: "x" }))).toMatch(/not the one the dataset names/);
    expect(run((p) => {
      p.old.format_manifest = { ...p.old.format_manifest, ruleset_hash: "x" };
      p.old.dataset_manifest = p.old.format_manifest;
    })).toMatch(/differ in more than the Showdown commit/);
    expect(run((p) => {
      p.old.pin = p.next.pin;
      p.old.format_manifest = p.next.format_manifest;
      p.old.dataset_manifest = p.next.format_manifest;
    })).toMatch(/same pin/);
    expect(run((p) => (p.next.splits.validation = []))).toMatch(/different validation splits/);
    expect(run((p) => delete p.old.splits.validation)).toMatch(/different validation splits/);
  });

  it("refuses a negative control whose sample is not clean", () => {
    const line = JSON.parse(readFileSync(join(SOURCE, "teams-dev.jsonl"), "utf8").split("\n")[0] as string);
    expect(() => collectPinFacts(engine, emptyDataset(JSON.stringify({ ...line, team_hash: "0".repeat(64) })), FORMAT, labelSet)).toThrow(/sample is not clean/);
  });

  it("refuses a dataset with no team", () => {
    expect(() => collectPinFacts(engine, emptyDataset(), FORMAT, labelSet)).toThrow(/holds no team/);
  });
});

/** A dataset directory whose splits hold `line` (or nothing). */
function emptyDataset(line?: string): string {
  const dir = join(scratch, `one${n++}`);
  cpSync(generatedUnderOld, dir, { recursive: true });
  for (const split of ["dev", "validation"]) writeFileSync(join(dir, `teams-${split}.jsonl`), line === undefined ? "" : `${line}\n`);
  return dir;
}
