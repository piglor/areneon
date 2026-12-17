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

// The frozen inputs are the only golden data a sample may read: a read of the live golden fixtures fails.
const LIVE_GOLDEN = /[\\/]fixtures[\\/]showdown[\\/]/;
vi.mock("node:fs", async (original) => {
  const real = await original<typeof import("node:fs")>();
  const readFileSync = ((path: Parameters<typeof real.readFileSync>[0], ...rest: unknown[]) => {
    if (typeof path !== "number" && LIVE_GOLDEN.test(String(path))) throw new Error("a read of the live golden fixtures is blocked in this test");
    return (real.readFileSync as (...args: unknown[]) => unknown)(path, ...rest);
  }) as typeof real.readFileSync;
  return { ...real, readFileSync, default: { ...real, readFileSync } };
});

const { DEFAULT_SHOWDOWN_DIR, EngineError, loadEngine } = await import("../src/engine.ts");
const { EpisodeError, readEpisode } = await import("../src/episode-io.ts");
const { goldenBattle, goldenTeamVocabulary, syntheticFixtureHashes, syntheticTeam } = await import("../src/golden.ts");
const { pinnedEngine } = await import("../src/own-team-stats.ts");
const { loadSampleEngine, SAMPLE_ENGINE_DIR, SAMPLE_SHOWDOWN_COMMIT } = await import("../src/sample-engine.ts");
const { sampleSyntheticTeam } = await import("../src/sample-inputs.ts");
const { contractSamples, SAMPLES_DIR } = await import("../src/samples.ts");

const REFUSED = "v1/episode/reader-invalid/sparring-synthetic.json";
// The reader refuses a sparring Episode before it looks for an engine, so the control needs one that passes every earlier check.
const READABLE = "v1/episode/valid/p1.json";
const committed = (file: string): unknown => JSON.parse(readFileSync(join(SAMPLES_DIR, file), "utf8"));

describe("the contract samples with the live engine unavailable", () => {
  it("negative control: a read of the live engine fails, directly and through an omitted option", async () => {
    expect(() => pinnedEngine()).toThrow(EngineError);
    const known_synthetic = syntheticFixtureHashes(loadSampleEngine(), sampleSyntheticTeam());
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

  it("captures every sample and checks a reader-invalid one on the frozen engine alone", async () => {
    const engine = loadSampleEngine();
    const samples = await contractSamples(engine);
    expect(Object.keys(samples).length).toBeGreaterThan(20);
    const known_synthetic = syntheticFixtureHashes(engine, sampleSyntheticTeam());
    await expect(readEpisode(committed(REFUSED), { known_synthetic, engine })).rejects.toThrow(EpisodeError);
  }, 120_000);
});
