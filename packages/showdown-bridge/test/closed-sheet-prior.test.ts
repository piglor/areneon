// The closed-sheet belief record: the learner's prior is the one it names by hash, and the scripted baseline keeps its own.
import { cpSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { createHash } from "node:crypto";
import { afterAll, describe, expect, it } from "vitest";
import { ClosedSheetPriorError, closedSheetFiles, fileNamedByHash, loadClosedSheetBelief, readClosedSheetBelief } from "../src/closed-sheet-prior.ts";
import { exportEngineData } from "../src/engine-data.ts";
import { loadEngine } from "../src/engine.ts";
import { generatorConfigHash } from "../src/generator-prior.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { readTeamGeneratorConfig } from "../src/team-records.ts";
import { readUsagePrior, usagePriorHash } from "../src/usage-prior.ts";

const ROOT = join(import.meta.dirname, "..", "..", "..");
const MODEL = join(ROOT, "config", "opponent-model", GOLDEN_FORMAT);
const vocabulary = goldenTeamVocabulary();
const scratch = mkdtempSync(join(tmpdir(), "closed-sheet-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

describe("the closed-sheet belief record", () => {
  const record = loadClosedSheetBelief(ROOT, GOLDEN_FORMAT);

  it("names the 70/30 mixture prior, its role-sets fill and its generator config, all of which are committed and agree", () => {
    const files = closedSheetFiles(ROOT, GOLDEN_FORMAT);
    expect(basename(files.generator_prior_file)).toBe("generator-matched.mixture-r-v1.a2eddd7d.json");
    expect(record.prior_hash).toBe("349653dcf914e35c1f3d38e47081f8c16c8fc198f18e4d0b17f53bd3288a19ff");
    const prior = readUsagePrior(JSON.parse(readFileSync(files.generator_prior_file, "utf8")), vocabulary);
    expect(usagePriorHash(prior)).toBe(record.prior_hash);
    const generator = readTeamGeneratorConfig(JSON.parse(readFileSync(files.generator_file, "utf8")), exportEngineData(loadEngine(), GOLDEN_FORMAT));
    expect(generatorConfigHash(generator)).toBe(record.generator_config_hash);
    expect(prior.source.kind === "generator-matched" && prior.source.generator_config_hash).toBe(record.generator_config_hash);
    const fill = readUsagePrior(JSON.parse(readFileSync(files.role_sets_prior_file, "utf8")), vocabulary);
    expect(usagePriorHash(fill)).toBe(record.role_sets_prior_hash);
    expect(fill.source.kind === "role-sets" && fill.source.fill_prior_hash).toBe(record.prior_hash);
  });

  it("finds a file by its hash, not by its name, and refuses a hash no file has", () => {
    const dir = join(scratch, "renamed");
    mkdirSync(dir);
    cpSync(MODEL, dir, { recursive: true });
    renameSync(join(dir, "generator-matched.mixture-r-v1.a2eddd7d.json"), join(dir, "generator-matched.elsewhere.json"));
    expect(basename(fileNamedByHash(dir, "generator-matched.", record.prior_hash))).toBe("generator-matched.elsewhere.json");
    rmSync(join(dir, "generator-matched.elsewhere.json"));
    expect(() => fileNamedByHash(dir, "generator-matched.", record.prior_hash)).toThrow(ClosedSheetPriorError);
    expect(() => closedSheetFiles(ROOT, GOLDEN_FORMAT, dir)).toThrow(/no committed file has the hash the closed-sheet belief record names/);
  });

  it("reports a corrupt file as a ClosedSheetPriorError, and hashes a file again when it changes", () => {
    const dir = join(scratch, "corrupt");
    mkdirSync(dir);
    const file = join(dir, "generator-matched.x.json");
    writeFileSync(file, "{}");
    const hashOfEmpty = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a";
    expect(fileNamedByHash(dir, "generator-matched.", hashOfEmpty)).toBe(file);
    expect(fileNamedByHash(dir, "generator-matched.", hashOfEmpty)).toBe(file); // the second lookup is the cached one
    writeFileSync(file, '{"a": 1}');
    expect(() => fileNamedByHash(dir, "generator-matched.", hashOfEmpty)).toThrow(ClosedSheetPriorError);
    writeFileSync(file, "{not json");
    expect(() => fileNamedByHash(dir, "generator-matched.", hashOfEmpty)).toThrow(/not valid JSON/);
  });

  it("is read closed: another format, an extra or missing field, a bad hash and a second record are refused", () => {
    expect(() => readClosedSheetBelief({ ...record }, "gen9other")).toThrow(/another format/);
    expect(() => readClosedSheetBelief({ ...record, extra: 1 }, GOLDEN_FORMAT)).toThrow(/exactly its own fields/);
    expect(() => readClosedSheetBelief({ ...record, schema_version: 2 }, GOLDEN_FORMAT)).toThrow(/schema version 1/);
    expect(() => readClosedSheetBelief({ ...record, prior_hash: "E636" }, GOLDEN_FORMAT)).toThrow(/prior_hash is a SHA-256/);
    expect(() => readClosedSheetBelief([], GOLDEN_FORMAT)).toThrow(/is an object/);
    const dir = join(scratch, "two");
    mkdirSync(dir);
    writeFileSync(join(dir, "closed-sheet-belief.v1.a.json"), "{}");
    writeFileSync(join(dir, "closed-sheet-belief.v1.b.json"), "{}");
    expect(() => loadClosedSheetBelief(ROOT, GOLDEN_FORMAT, dir)).toThrow(/exactly one/);
  });
});

describe("the scripted baseline", () => {
  it("keeps its own record, byte for byte as admitted (its prior is uniform-v1, not the closed-sheet prior)", () => {
    const bytes = readFileSync(join(ROOT, "config", "baselines", "damage-aware.v2.a2eddd7d.json"));
    expect(createHash("sha256").update(bytes).digest("hex")).toBe("d29e61129cc7cc336dca2ed903e6df1a9e399d4e55b1e88aaa2885813ce35cf3");
    expect(JSON.parse(bytes.toString("utf8")).assumed_set.prior_hash).toBe("5492788e560265a26ed5cc87b20fb073cd4b3f46b4d04830b4ccf53ddc3c8e8a");
  });
});
