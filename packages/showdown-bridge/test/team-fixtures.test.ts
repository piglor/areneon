import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { syntheticFixtureHashes, syntheticTeam, TEAMS_DIR, teamFixtureFiles, teamFixtureManifest } from "../src/golden.ts";
import { loadEngine } from "../src/index.ts";
import { TeamFixturesError, teamFixtures } from "../src/team-fixtures.ts";

describe("teamFixtures", () => {
  const live = teamFixtures(ACTIVE_FORMAT);

  it("resolves a format to its directory, its pastes, its manifest and its datasets", () => {
    expect(live.format_id).toBe(ACTIVE_FORMAT);
    expect(live.dir).toBe(TEAMS_DIR);
    expect(live.files()).toEqual(teamFixtureFiles());
    expect(live.manifest()).toEqual(teamFixtureManifest());
    expect(live.paste("legal-synthetic.txt")).toBe(readFileSync(join(TEAMS_DIR, "legal-synthetic.txt"), "utf8"));
    expect(live.datasetDir("fixtures-v1")).toBe(join(TEAMS_DIR, "datasets", "fixtures-v1"));
  });

  it("hashes the synthetic teams there are for the golden team it is given, as the live reader does", () => {
    const engine = loadEngine();
    const golden = syntheticTeam();
    expect(live.syntheticHashes(engine, golden)).toEqual(syntheticFixtureHashes(engine, golden));
    expect(live.syntheticHashes(engine, golden).size).toBeGreaterThan(live.files().length);
  });

  it("reads the format it is given, from the root it is given", () => {
    const root = mkdtempSync(join(tmpdir(), "areneon-team-fixtures-"));
    try {
      mkdirSync(join(root, "gen9other"));
      writeFileSync(join(root, "gen9other", "a.txt"), "paste a\n");
      writeFileSync(join(root, "gen9other", "b.txt"), "paste b\n");
      writeFileSync(join(root, "gen9other", "manifest.json"), '{"format_id":"gen9other"}');
      const other = teamFixtures("gen9other", root);
      expect(other.dir).toBe(join(root, "gen9other"));
      expect(other.files()).toEqual(["a.txt", "b.txt"]);
      expect(other.paste("b.txt")).toBe("paste b\n");
      expect(other.manifest()).toEqual({ format_id: "gen9other" });
      expect(other.datasetDir("d")).toBe(join(root, "gen9other", "datasets", "d"));
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("has no default format and refuses a format with no directory or a name that is not a plain id", () => {
    expect(() => teamFixtures(undefined as unknown as string)).toThrow(TeamFixturesError);
    expect(() => teamFixtures("")).toThrow(TeamFixturesError);
    expect(() => teamFixtures("../teams")).toThrow(TeamFixturesError);
    expect(() => teamFixtures("gen9nosuchformat")).toThrow(TeamFixturesError);
  });

  it("refuses a paste name that leaves the directory or is not a paste", () => {
    expect(() => live.paste("../manifest.json")).toThrow(TeamFixturesError);
    expect(() => live.paste("sub/legal-synthetic.txt")).toThrow(TeamFixturesError);
    expect(() => live.datasetDir("../x")).toThrow(TeamFixturesError);
  });
});

// The test files that moved onto the helper: none of them reads the team fixtures by the live directory constant,
// the live manifest readers or a path literal.
const TEST_DIR = fileURLToPath(new URL("./", import.meta.url));
const MOVED = [
  "cts", "hypothetical-preview", "mechanics-cli", "mechanics-damage-history", "mechanics-differential", "mechanics-history-draws", "mechanics-outcome",
  "mechanics-probe", "mechanics-speed-battle", "mechanics-stats", "native-probe-backend", "policy-worker.python", "preview-payoff", "private-records",
  "probe-outcome-variant", "reply-model", "team-inventory", "teams",
].map((name) => join(TEST_DIR, `${name}.test.ts`));
const LIVE_TEAM_READS: [string, RegExp][] = [
  ["the live team directory", /\bTEAMS_DIR\b/],
  ["a live manifest reader", /\b(teamFixtureFiles|teamFixtureManifest)\b/],
  ["a team fixtures path", /fixtures\/teams/],
];
const liveTeamReads = (source: string): string[] => {
  const code = source.split("\n").filter((line) => !/^\s*(\/\/|\/\*|\*)/.test(line)).join("\n");
  return LIVE_TEAM_READS.filter(([, pattern]) => pattern.test(code)).map(([what]) => what);
};

describe("the tests that read team fixtures", () => {
  it("name the format at the call site and read no live constant", () => {
    for (const file of MOVED) expect([file, liveTeamReads(readFileSync(file, "utf8"))]).toEqual([file, []]);
    for (const file of MOVED) expect([file, /\bteamFixtures\(/.test(readFileSync(file, "utf8"))]).toEqual([file, true]);
  });

  it("negative control: the scan sees each live read", () => {
    expect(liveTeamReads("join(TEAMS_DIR, file)")).toEqual(["the live team directory"]);
    expect(liveTeamReads("const f = teamFixtureFiles();")).toEqual(["a live manifest reader"]);
    expect(liveTeamReads("const m = teamFixtureManifest();")).toEqual(["a live manifest reader"]);
    expect(liveTeamReads("const d = 'fixtures/teams/x';")).toEqual(["a team fixtures path"]);
    expect(liveTeamReads("// TEAMS_DIR is not read here\nconst t = teamFixtures(ACTIVE_FORMAT);")).toEqual([]);
  });
});

// The tests that take the hashes of the synthetic teams from the helper, with the golden team named at the call site.
const MOVED_HASHES = [
  "candidate-features-2-transport", "candidate-features-outcome-transport", "candidate-features-transport", "chunked-file", "episode",
  "hypothetical-preview", "jcs-fast", "observation", "own-team-stats", "policy-actor", "policy-worker.python", "private-records",
  "private-training-loader", "spool-fast", "team-sheet-binding", "training-loader-routed", "training-loader", "verify-once",
].map((name) => join(TEST_DIR, `${name}.test.ts`));

describe("the tests that need the hashes of the synthetic teams", () => {
  it("take them from the helper, and read no live reader", () => {
    for (const file of MOVED_HASHES) {
      const source = readFileSync(file, "utf8");
      expect([file, /\bsyntheticFixtureHashes\b/.test(source), /\.syntheticHashes\(/.test(source)]).toEqual([file, false, true]);
    }
  });
});

// The other packages' test files that read the team fixtures: they go through the helper (or the one local helper that
// does), with the format named in the file, and none builds a `fixtures/teams` path or reads the live constant.
const PACKAGES = join(TEST_DIR, "../../");
const THROUGH_HELPER = [
  "bot-client/test/local-battle.ts",
  "local-server/test/harness-fixtures.ts",
  "team-dataset/test/shards/paths.ts",
  "team-dataset/test/sheet-transport.test.ts",
  "team-dataset/test/differential-kernel.test.ts",
  "team-dataset/test/differential-native-fresh.test.ts",
  "team-dataset/test/differential-native-seat.test.ts",
  "team-dataset/test/differential-native.test.ts",
  "team-dataset/test/native-wave-real-host.test.ts",
  "team-dataset/test/native-wave-ring-real.test.ts",
  "team-dataset/test/native-wave-run-ring-real.test.ts",
].map((file) => join(PACKAGES, file));
const READ_LOCAL_HELPER = ["bot-client/test/session-cli.test.ts", "bot-client/test/session.test.ts"].map((file) => join(PACKAGES, file));

describe("the other packages' tests that read team fixtures", () => {
  it("call the helper with the format they pin, and build no fixtures path", () => {
    for (const file of THROUGH_HELPER) {
      const source = readFileSync(file, "utf8");
      expect([file, liveTeamReads(source), /\bteamFixtures\(/.test(source), /\bsyntheticFixtureHashes\b/.test(source)]).toEqual([file, [], true, false]);
    }
  });

  it("read the pastes through the local helper's fixtures, not a directory constant", () => {
    for (const file of READ_LOCAL_HELPER) expect([file, liveTeamReads(readFileSync(file, "utf8"))]).toEqual([file, []]);
  });
});
