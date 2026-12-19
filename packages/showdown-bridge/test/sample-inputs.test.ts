import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { battleStateSpecSamples } from "../src/battle-state-spec-samples.ts";
import { SAMPLE_FORMAT } from "../src/sample-inputs.ts";
import { loadSampleEngine, SAMPLE_SHOWDOWN_COMMIT } from "../src/sample-engine.ts";
import {
  parseSampleInputs,
  readSampleInput,
  SAMPLE_INPUT_NAMES,
  SAMPLE_INPUTS_DIR,
  SAMPLE_INPUTS_MANIFEST,
  sampleMoveClasses,
  SampleInputsError,
  SAMPLE_FORMAT,
  sampleSyntheticFixtureHashes,
  sampleSyntheticTeam,
  sampleTeamFiles,
  sampleTeamPaste,
} from "../src/sample-inputs.ts";
import { importPaste } from "../src/teams.ts";
import { teamHash } from "../src/team-class.ts";

const text = readFileSync(SAMPLE_INPUTS_MANIFEST, "utf8");
const sha = (bytes: Buffer | string): string => createHash("sha256").update(bytes).digest("hex");
const doctor = (change: (r: Record<string, unknown>) => void): string => {
  const copy = JSON.parse(text) as Record<string, unknown>;
  change(copy);
  return JSON.stringify(copy);
};

describe("the frozen sample inputs", () => {
  it("are taken at the sample commit and name every input with its hash", () => {
    const record = parseSampleInputs(text);
    expect(record.showdown_commit).toBe(SAMPLE_SHOWDOWN_COMMIT);
    expect(Object.keys(record.files).sort()).toEqual([...SAMPLE_INPUT_NAMES].sort());
  });

  it("hold exactly the recorded bytes, and nothing else sits beside them", () => {
    const record = parseSampleInputs(text);
    for (const [name, hash] of Object.entries(record.files)) expect([name, sha(readFileSync(join(SAMPLE_INPUTS_DIR, name)))]).toEqual([name, hash]);
    expect(readdirSync(SAMPLE_INPUTS_DIR).sort()).toEqual([...SAMPLE_INPUT_NAMES, "manifest.json", "teams"].sort());
  });

  it("read as the synthetic team and the move classes", () => {
    expect(sampleSyntheticTeam().length).toBe(6);
    expect(sampleMoveClasses().classes.protection).toContain("protect");
  });

  it.each<[string, (r: Record<string, unknown>) => void]>([
    ["an extra field", (r) => (r.extra = 1)],
    ["a missing field", (r) => delete r.files],
    ["an unknown schema_version", (r) => (r.schema_version = 2)],
    ["a short commit", (r) => (r.showdown_commit = "27c735b")],
    ["a file list that is not an object", (r) => (r.files = [])],
    ["a malformed file hash", (r) => (r.files = { ...(r.files as object), "synthetic-team.json": "xyz" })],
    ["an unknown file", (r) => (r.files = { ...(r.files as object), "other.json": "a".repeat(64) })],
    ["a missing file", (r) => delete (r.files as Record<string, unknown>)["move-classes.json"]],
  ])("refuse a record with %s", (_name, change) => {
    expect(() => parseSampleInputs(doctor(change))).toThrow(SampleInputsError);
  });

  it("refuse text that is not an object", () => {
    expect(() => parseSampleInputs("not json")).toThrow(SampleInputsError);
    expect(() => parseSampleInputs("[]")).toThrow(SampleInputsError);
  });

  it("refuse a file whose bytes moved, and a name that is not an input", () => {
    const dir = mkdtempSync(join(tmpdir(), "areneon-sample-inputs-"));
    try {
      for (const name of [...SAMPLE_INPUT_NAMES, "manifest.json"]) copyFileSync(join(SAMPLE_INPUTS_DIR, name), join(dir, name));
      expect(readSampleInput("move-classes.json", dir)).toBe(readFileSync(join(SAMPLE_INPUTS_DIR, "move-classes.json"), "utf8"));
      writeFileSync(join(dir, "move-classes.json"), `${readFileSync(join(dir, "move-classes.json"), "utf8")} `);
      expect(() => readSampleInput("move-classes.json", dir)).toThrow(SampleInputsError);
      expect(() => readSampleInput("engine-data.json", dir)).toThrow(SampleInputsError);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("refuse a moved byte in a file the battle-state binding reads, on the spec-sample path", () => {
    const dir = mkdtempSync(join(tmpdir(), "areneon-sample-inputs-"));
    try {
      for (const name of [...SAMPLE_INPUT_NAMES, "manifest.json"]) copyFileSync(join(SAMPLE_INPUTS_DIR, name), join(dir, name));
      const engine = loadSampleEngine();
      expect(Object.keys(battleStateSpecSamples(engine, SAMPLE_FORMAT, dir).valid)).toEqual(["battle-state-spec/v1"]);
      for (const name of ["engine-data-2.json", "team-vocabulary.summary.json"]) {
        const bytes = readFileSync(join(SAMPLE_INPUTS_DIR, name));
        bytes[bytes.length - 2] = bytes[bytes.length - 2] === 0x20 ? 0x0a : 0x20;
        writeFileSync(join(dir, name), bytes);
        expect(() => battleStateSpecSamples(engine, SAMPLE_FORMAT, dir)).toThrow(SampleInputsError);
        copyFileSync(join(SAMPLE_INPUTS_DIR, name), join(dir, name));
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("the frozen sample teams and sample format", () => {
  const record = parseSampleInputs(text);

  it("name the format the samples are captured for, and every paste with its hash", () => {
    expect(SAMPLE_FORMAT).toBe(record.format_id);
    expect(SAMPLE_FORMAT).toMatch(/^[a-z0-9]{1,64}$/);
    expect(sampleTeamFiles()).toEqual(Object.keys(record.teams).sort());
    expect(sampleTeamFiles()).toContain("legal-synthetic.txt");
    expect(sampleTeamFiles()).toContain("legal-opponent.txt");
  });

  it("hold exactly the recorded bytes, and nothing else sits beside them", () => {
    for (const [name, hash] of Object.entries(record.teams)) expect([name, sha(readFileSync(join(SAMPLE_INPUTS_DIR, "teams", name)))]).toEqual([name, hash]);
    expect(readdirSync(join(SAMPLE_INPUTS_DIR, "teams")).sort()).toEqual(Object.keys(record.teams).sort());
  });

  it("read as pastes the frozen engine imports, and give the hashes of the synthetic teams there are", () => {
    const engine = loadSampleEngine();
    const known = sampleSyntheticFixtureHashes(engine);
    expect(known.has(teamHash(sampleSyntheticTeam()))).toBe(true);
    for (const file of sampleTeamFiles()) expect([file, known.has(teamHash(importPaste(engine, sampleTeamPaste(file))))]).toEqual([file, true]);
  });

  it.each<[string, (r: Record<string, unknown>) => void]>([
    ["a malformed format id", (r) => (r.format_id = "Gen9 VGC")],
    ["no format id", (r) => delete r.format_id],
    ["no team list", (r) => delete r.teams],
    ["an empty team list", (r) => (r.teams = {})],
    ["a team list that is not an object", (r) => (r.teams = [])],
    ["a paste name with a path in it", (r) => (r.teams = { "../x.txt": "a".repeat(64) })],
    ["a malformed paste hash", (r) => (r.teams = { "legal-synthetic.txt": "xyz" })],
  ])("refuse a record with %s", (_name, change) => {
    expect(() => parseSampleInputs(doctor(change))).toThrow(SampleInputsError);
  });

  it("refuse a paste whose bytes moved, and a name that is not a frozen paste", () => {
    const dir = mkdtempSync(join(tmpdir(), "areneon-sample-teams-"));
    try {
      copyFileSync(join(SAMPLE_INPUTS_DIR, "manifest.json"), join(dir, "manifest.json"));
      mkdirSync(join(dir, "teams"));
      for (const name of sampleTeamFiles()) copyFileSync(join(SAMPLE_INPUTS_DIR, "teams", name), join(dir, "teams", name));
      expect(sampleTeamPaste("legal-synthetic.txt", dir)).toBe(readFileSync(join(SAMPLE_INPUTS_DIR, "teams", "legal-synthetic.txt"), "utf8"));
      writeFileSync(join(dir, "teams", "legal-synthetic.txt"), `${sampleTeamPaste("legal-synthetic.txt", dir)}\n`);
      expect(() => sampleTeamPaste("legal-synthetic.txt", dir)).toThrow(SampleInputsError);
      expect(() => sampleTeamPaste("not-a-team.txt", dir)).toThrow(SampleInputsError);
      expect(() => sampleTeamPaste("../manifest.json", dir)).toThrow(SampleInputsError);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
