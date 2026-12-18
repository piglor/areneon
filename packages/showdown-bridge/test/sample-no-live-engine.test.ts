// The contract samples are captured and checked with the live Showdown engine made unavailable: any read of it, direct or
// through a helper that falls back to the pin when it is not given an engine, fails here. (The text scan in
// `sample-engine.test.ts` is the fast first check; it cannot see an omitted option or an imported helper.)
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";

// An allowlist: `loadEngine` answers only for the frozen build directory at the sample commit. Everything else is refused,
// the live pin (no arguments, or its directory) and any other directory or commit alike.
vi.mock("../src/engine.ts", async (original) => {
  const real = await original<typeof import("../src/engine.ts")>();
  const { readFileSync: read } = await import("node:fs");
  const { resolve } = await import("node:path");
  const { fileURLToPath: toPath } = await import("node:url");
  const frozenDir = process.env.ARENEON_SAMPLE_ENGINE_DIR ?? toPath(new URL("../../../.tmp/sample-engine/pokemon-showdown", import.meta.url));
  const frozenCommit = (JSON.parse(read(toPath(new URL("../../../fixtures/contracts/sample-engine.json", import.meta.url)), "utf8")) as { showdown_commit: string }).showdown_commit;
  return {
    ...real,
    loadEngine: (dir?: string, commit?: string) => {
      if (dir === undefined || commit === undefined || resolve(dir) !== resolve(frozenDir) || commit !== frozenCommit) {
        throw new real.EngineError("the Showdown engine is blocked in this test: only the frozen sample build is allowed");
      }
      return real.loadEngine(dir, commit);
    },
  };
});

// The frozen inputs are the only golden or team data a sample may read: any read or lookup of the live golden fixtures fails,
// whichever way it is made (sync, callback or promise; read, list, stat, open or exists).
const { SYNC, PROMISED, guarded } = vi.hoisted(() => {
  const LIVE_GOLDEN = /[\\/]fixtures[\\/](showdown|teams)([\\/]|$)/;
  const BLOCKED = "a read of the live golden or team fixtures is blocked in this test";
  const SYNC = ["readFileSync", "readdirSync", "existsSync", "statSync", "lstatSync", "openSync", "accessSync", "readFile", "readdir", "stat", "lstat", "open", "access", "createReadStream"];
  const PROMISED = ["readFile", "readdir", "stat", "lstat", "open", "access"];
  const live = (path: unknown): boolean => typeof path !== "number" && typeof path !== "object" ? LIVE_GOLDEN.test(String(path)) : path instanceof URL && LIVE_GOLDEN.test(path.pathname);
  const guarded = <T extends Record<string, unknown>>(real: T, names: string[], reject: boolean): T => {
    const wrapped: Record<string, unknown> = {};
    for (const name of names) {
      const fn = real[name];
      if (typeof fn !== "function") continue;
      wrapped[name] = (path: unknown, ...rest: unknown[]) => {
        if (live(path)) {
          if (reject) return Promise.reject(new Error(BLOCKED));
          throw new Error(BLOCKED);
        }
        return (fn as (...args: unknown[]) => unknown)(path, ...rest);
      };
    }
    return { ...real, ...wrapped };
  };
  return { SYNC, PROMISED, guarded };
});
vi.mock("node:fs", async (original) => {
  const real = await original<typeof import("node:fs")>();
  const wrapped = { ...guarded(real as unknown as Record<string, unknown>, SYNC, false), promises: guarded(real.promises as unknown as Record<string, unknown>, PROMISED, true) };
  return { ...wrapped, default: wrapped };
});
vi.mock("node:fs/promises", async (original) => {
  const real = await original<typeof import("node:fs/promises")>();
  const wrapped = guarded(real as unknown as Record<string, unknown>, PROMISED, true);
  return { ...wrapped, default: wrapped };
});

const { DEFAULT_SHOWDOWN_DIR, EngineError, loadEngine } = await import("../src/engine.ts");
const { EpisodeError, readEpisode } = await import("../src/episode-io.ts");
const { GOLDEN_DIR, goldenBattle, goldenTeamVocabulary, syntheticFixtureHashes, syntheticTeam, TEAMS_DIR } = await import("../src/golden.ts");
const { pinnedEngine } = await import("../src/own-team-stats.ts");
const { loadSampleEngine, SAMPLE_ENGINE_DIR, SAMPLE_SHOWDOWN_COMMIT } = await import("../src/sample-engine.ts");
const { sampleSyntheticFixtureHashes, sampleSyntheticTeam } = await import("../src/sample-inputs.ts");
const { contractSamples, SAMPLES_DIR } = await import("../src/samples.ts");

const REFUSED = "v1/episode/reader-invalid/sparring-synthetic.json";
// The reader refuses a sparring Episode before it looks for an engine, so the control needs one that passes every earlier check.
const READABLE = "v1/episode/valid/p1.json";
const committed = (file: string): unknown => JSON.parse(readFileSync(join(SAMPLES_DIR, file), "utf8"));

describe("the contract samples with the live engine unavailable", () => {
  it("negative control: a read of the live engine fails, directly and through an omitted option", async () => {
    expect(() => pinnedEngine()).toThrow(EngineError);
    const known_synthetic = sampleSyntheticFixtureHashes(loadSampleEngine());
    await expect(readEpisode(committed(READABLE), { known_synthetic })).rejects.toThrow(EngineError);
  });

  it("negative control: the allowlist refuses any engine but the frozen build at the sample commit", () => {
    expect(() => loadEngine(DEFAULT_SHOWDOWN_DIR, SAMPLE_SHOWDOWN_COMMIT)).toThrow(/blocked/);
    expect(() => loadEngine(SAMPLE_ENGINE_DIR, "0".repeat(40))).toThrow(/blocked/);
    expect(() => loadEngine(`${SAMPLE_ENGINE_DIR}-other`, SAMPLE_SHOWDOWN_COMMIT)).toThrow(/blocked/);
    expect(() => loadEngine(SAMPLE_ENGINE_DIR)).toThrow(/blocked/);
  });

  it("negative control: a read of the live golden fixtures fails, through each helper that reads them", () => {
    expect(() => syntheticTeam()).toThrow(/live golden/);
    expect(() => goldenTeamVocabulary()).toThrow(/live golden/);
    expect(() => goldenBattle(loadSampleEngine())).toThrow(/live golden/);
  });

  it("negative control: a read of the live team fixtures fails, through each helper that reads them", () => {
    expect(() => syntheticFixtureHashes(loadSampleEngine(), sampleSyntheticTeam())).toThrow(/live golden/);
  });

  it("negative control: a lookup, a listing and a promise read of the live golden fixtures fail too", async () => {
    const fs = await import("node:fs");
    const fsp = await import("node:fs/promises");
    expect(() => fs.existsSync(join(GOLDEN_DIR, "synthetic-team.json"))).toThrow(/live golden/);
    expect(() => fs.readdirSync(GOLDEN_DIR)).toThrow(/live golden/);
    expect(() => fs.readdirSync(TEAMS_DIR)).toThrow(/live golden/);
    expect(() => fs.readFileSync(join(TEAMS_DIR, "legal-synthetic.txt"))).toThrow(/live golden/);
    expect(() => fs.statSync(GOLDEN_DIR)).toThrow(/live golden/);
    await expect(fsp.readFile(join(GOLDEN_DIR, "synthetic-team.json"))).rejects.toThrow(/live golden/);
    await expect(fs.promises.readdir(GOLDEN_DIR)).rejects.toThrow(/live golden/);
    expect(fs.existsSync(SAMPLES_DIR)).toBe(true);
  });

  it("captures every sample and checks a reader-invalid one on the frozen engine alone", async () => {
    const engine = loadSampleEngine();
    const samples = await contractSamples(engine);
    expect(Object.keys(samples).length).toBeGreaterThan(20);
    const known_synthetic = sampleSyntheticFixtureHashes(engine);
    await expect(readEpisode(committed(REFUSED), { known_synthetic, engine })).rejects.toThrow(EpisodeError);
  }, 120_000);
});
