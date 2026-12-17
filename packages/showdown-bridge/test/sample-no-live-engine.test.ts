// The contract samples are captured and checked with the live Showdown engine made unavailable: any read of it, direct or
// through a helper that falls back to the pin when it is not given an engine, fails here. (The text scan in
// `sample-engine.test.ts` is the fast first check; it cannot see an omitted option or an imported helper.)
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";

// `loadEngine` with no directory or no commit is the live pin (`DEFAULT_SHOWDOWN_DIR`, `PINNED_SHOWDOWN_COMMIT`): refused.
vi.mock("../src/engine.ts", async (original) => {
  const real = await original<typeof import("../src/engine.ts")>();
  return {
    ...real,
    loadEngine: (dir?: string, commit?: string) => {
      if (dir === undefined || commit === undefined || dir === real.DEFAULT_SHOWDOWN_DIR) {
        throw new real.EngineError("the live Showdown engine is blocked in this test");
      }
      return real.loadEngine(dir, commit);
    },
  };
});

const { EngineError } = await import("../src/engine.ts");
const { EpisodeError, readEpisode } = await import("../src/episode-io.ts");
const { syntheticFixtureHashes } = await import("../src/golden.ts");
const { pinnedEngine } = await import("../src/own-team-stats.ts");
const { loadSampleEngine } = await import("../src/sample-engine.ts");
const { contractSamples, SAMPLES_DIR } = await import("../src/samples.ts");

const REFUSED = "v1/episode/reader-invalid/sparring-synthetic.json";
// The reader refuses a sparring Episode before it looks for an engine, so the control needs one that passes every earlier check.
const READABLE = "v1/episode/valid/p1.json";
const committed = (file: string): unknown => JSON.parse(readFileSync(join(SAMPLES_DIR, file), "utf8"));

describe("the contract samples with the live engine unavailable", () => {
  it("negative control: a read of the live engine fails, directly and through an omitted option", async () => {
    expect(() => pinnedEngine()).toThrow(EngineError);
    const known_synthetic = syntheticFixtureHashes(loadSampleEngine());
    await expect(readEpisode(committed(READABLE), { known_synthetic })).rejects.toThrow(EngineError);
  });

  it("captures every sample and checks a reader-invalid one on the frozen engine alone", async () => {
    const engine = loadSampleEngine();
    const samples = await contractSamples(engine);
    expect(Object.keys(samples).length).toBeGreaterThan(20);
    const known_synthetic = syntheticFixtureHashes(engine);
    await expect(readEpisode(committed(REFUSED), { known_synthetic, engine })).rejects.toThrow(EpisodeError);
  }, 120_000);
});
