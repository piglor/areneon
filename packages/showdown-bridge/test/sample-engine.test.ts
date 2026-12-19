import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { engineDataHash, exportEngineData } from "../src/engine-data.ts";
import { SAMPLE_FORMAT } from "../src/sample-inputs.ts";
import {
  loadSampleEngine,
  parseSampleEngine,
  SAMPLE_ENGINE_FILE,
  SAMPLE_SHOWDOWN_COMMIT,
  SampleEngineError,
} from "../src/sample-engine.ts";
import { exportTeamVocabulary, teamVocabularyHash } from "../src/team-vocabulary.ts";

const text = readFileSync(SAMPLE_ENGINE_FILE, "utf8");
const doctor = (change: (r: Record<string, unknown>) => void): string => {
  const copy = JSON.parse(text) as Record<string, unknown>;
  change(copy);
  return JSON.stringify(copy);
};

describe("the sample engine record", () => {
  it("names the commit the samples are captured at", () => {
    const record = parseSampleEngine(text);
    expect(SAMPLE_SHOWDOWN_COMMIT).toBe(record.showdown_commit);
    expect(record.showdown_commit).toMatch(/^[0-9a-f]{40}$/);
  });

  it.each<[string, (r: Record<string, unknown>) => void]>([
    ["an extra field", (r) => (r.extra = 1)],
    ["a missing field", (r) => delete r.vocabulary_hash],
    ["a short commit", (r) => (r.showdown_commit = "27c735b")],
    ["a malformed data hash", (r) => (r.engine_data_hash = "xyz")],
    ["an unknown schema_version", (r) => (r.schema_version = 2)],
  ])("refuses %s", (_name, change) => {
    expect(() => parseSampleEngine(doctor(change))).toThrow(SampleEngineError);
  });

  it("refuses text that is not an object", () => {
    expect(() => parseSampleEngine("not json")).toThrow(SampleEngineError);
    expect(() => parseSampleEngine("[]")).toThrow(SampleEngineError);
  });

  it("refuses a missing build, naming the make target", () => {
    const dir = mkdtempSync(join(tmpdir(), "areneon-sample-engine-"));
    try {
      expect(() => loadSampleEngine(dir)).toThrow(/make sample-engine/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("the frozen engine build", () => {
  const engine = loadSampleEngine();

  it("is at the sample commit and exports the recorded data", () => {
    const record = parseSampleEngine(text);
    expect(engine.commit).toBe(record.showdown_commit);
    expect(engineDataHash(exportEngineData(engine, SAMPLE_FORMAT))).toBe(record.engine_data_hash);
  });

  it("derives the recorded team vocabulary", () => {
    const record = parseSampleEngine(text);
    expect(teamVocabularyHash(exportTeamVocabulary(engine, SAMPLE_FORMAT))).toBe(record.vocabulary_hash);
  }, 120_000);
});

// A contract sample is captured and checked at the sample commit only. Reading the live pin (the constant, the
// submodule directory, or `loadEngine()` with its defaults) from a generator would tie a sample to the live engine again.
const SRC = fileURLToPath(new URL("../src/", import.meta.url));
const HERE = fileURLToPath(new URL("../", import.meta.url));
const GENERATORS = [
  ...readdirSync(SRC)
    .filter((f) => f === "samples.ts" || f.endsWith("-samples.ts"))
    .map((f) => join(SRC, f)),
  join(HERE, "scripts/capture-samples.ts"),
  join(HERE, "test/samples.test.ts"),
];

const LIVE_PIN_READS: [string, RegExp][] = [
  ["the live pin constant", /\bPINNED_SHOWDOWN_COMMIT\b/],
  ["the live engine directory", /\bDEFAULT_SHOWDOWN_DIR\b/],
  ["the submodule path", /vendor\/pokemon-showdown/],
  ["loadEngine with its defaults", /\bloadEngine\(\s*\)/],
  ["the live engine memo", /\bpinnedEngine\b/],
  ["the live golden directory", /\bGOLDEN_DIR\b/],
  ["the live golden battle", /\bgoldenBattle\b/],
  ["the live synthetic team", /\bsyntheticTeam\(/],
  ["the live golden vocabulary", /\bgoldenTeamVocabulary\b/],
  ["a live golden file name", /\b(MOVE_CLASSES_FILE|TEAM_VOCABULARY_FILE)\b/],
  ["the live golden fixtures path", /fixtures\/showdown/],
  ["a live engine-data file", /["'`/]engine-data(-2)?\.json/],
  ["the live team fixtures path", /fixtures\/teams/],
  ["a live team fixture reader", /\b(TEAMS_DIR|teamFixtureFiles|teamFixtureManifest|syntheticFixtureHashes)\b/],
  ["the active format", /\b(GOLDEN_FORMAT|ACTIVE_FORMAT)\b/],
];

// Each of these falls back to the live pin when it is not given `engine`, so a call must name one.
const NEEDS_ENGINE = ["readEpisode", "readEpisodeObserved", "episodeFromRecord", "loadTrainingSet", "policyActor"];
const callWithoutEngine = new RegExp(`\\b(${NEEDS_ENGINE.join("|")})\\(([^;]*)`, "g");

/** The live-pin reads in `source`, ignoring whole-line comments. */
function liveReads(source: string): string[] {
  const code = source
    .split("\n")
    .filter((line) => !/^\s*(\/\/|\/\*|\*)/.test(line))
    .join("\n");
  const reads = LIVE_PIN_READS.filter(([, pattern]) => pattern.test(code)).map(([what]) => what);
  for (const [, , rest] of code.matchAll(callWithoutEngine)) if (!/\bengine\b/.test(rest as string)) reads.push("a call that falls back to the live engine");
  return reads;
}

describe("the contract sample generators", () => {
  it("find every generator", () => {
    expect(GENERATORS.length).toBeGreaterThan(20);
    expect(GENERATORS.some((f) => f.endsWith("capture-samples.ts"))).toBe(true);
    expect(GENERATORS.some((f) => f.endsWith("backend-admission-samples.ts"))).toBe(true);
  });

  it("never read the live engine pin", () => {
    for (const file of GENERATORS) expect([file, liveReads(readFileSync(file, "utf8"))]).toEqual([file, []]);
  });

  it("negative control: the scan sees each way of reading the live pin", () => {
    expect(liveReads('import { PINNED_SHOWDOWN_COMMIT } from "./engine.ts";')).toEqual(["the live pin constant"]);
    expect(liveReads("const dir = DEFAULT_SHOWDOWN_DIR;")).toEqual(["the live engine directory"]);
    expect(liveReads('const dir = "vendor/pokemon-showdown";')).toEqual(["the submodule path"]);
    expect(liveReads("const engine = loadEngine( );")).toEqual(["loadEngine with its defaults"]);
    expect(liveReads("const engine = loadEngine(dir, commit);")).toEqual([]);
    expect(liveReads("const engine = pinnedEngine();")).toEqual(["the live engine memo"]);
    expect(liveReads("await readEpisode(value, { known_synthetic });")).toEqual(["a call that falls back to the live engine"]);
    expect(liveReads("await episodeFromRecord(record, 'p1', {\n team,\n known_synthetic: known,\n});")).toEqual(["a call that falls back to the live engine"]);
    expect(liveReads("await loadTrainingSet({ episodes, known_synthetic: known });")).toEqual(["a call that falls back to the live engine"]);
    expect(liveReads("await readEpisode(value, { known_synthetic, engine });")).toEqual([]);
    expect(liveReads("await loadTrainingSet({ episodes, engine, known_synthetic: known });")).toEqual([]);
    expect(liveReads("const record = await goldenBattle(engine);")).toEqual(["the live golden battle"]);
    expect(liveReads("const sets = syntheticTeam();")).toEqual(["the live synthetic team"]);
    expect(liveReads("join(GOLDEN_DIR, MOVE_CLASSES_FILE)")).toEqual(["the live golden directory", "a live golden file name"]);
    expect(liveReads("readTeamVocabulary(goldenTeamVocabulary())")).toEqual(["the live golden vocabulary"]);
    expect(liveReads("const f = 'fixtures/showdown/x';")).toEqual(["the live golden fixtures path"]);
    expect(liveReads("join(dir, 'engine-data-2.json')")).toEqual(["a live engine-data file"]);
    expect(liveReads("const known = syntheticFixtureHashes(engine, sampleSyntheticTeam());")).toEqual(["a live team fixture reader"]);
    expect(liveReads("const known = sampleSyntheticFixtureHashes(engine);")).toEqual([]);
    expect(liveReads("readFileSync(join(TEAMS_DIR, file))")).toEqual(["a live team fixture reader"]);
    expect(liveReads("const files = teamFixtureFiles();")).toEqual(["a live team fixture reader"]);
    expect(liveReads("const m = teamFixtureManifest();")).toEqual(["a live team fixture reader"]);
    expect(liveReads("const f = 'fixtures/teams/x';")).toEqual(["the live team fixtures path"]);
    expect(liveReads("const f = GOLDEN_FORMAT;")).toEqual(["the active format"]);
    expect(liveReads("const f = ACTIVE_FORMAT;")).toEqual(["the active format"]);
    expect(liveReads("const f = SAMPLE_FORMAT;")).toEqual([]);
    expect(liveReads("const paste = sampleTeamPaste(file);")).toEqual([]);
    expect(liveReads("const record = await sampleGoldenBattle(engine);")).toEqual([]);
    expect(liveReads("// PINNED_SHOWDOWN_COMMIT is not read here\nconst engine = loadSampleEngine();")).toEqual([]);
  });
});
