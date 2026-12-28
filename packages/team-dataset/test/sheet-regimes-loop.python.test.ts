// A run that trains on open-sheet and closed-sheet games, through the whole Python loop on CPU with the real policy worker and the real
// opponent belief: two generations, so the second one is played by a pair that was trained on both kinds of block and read back from its
// checkpoints. The same for a run whose self-play games are all closed and one whose games are all open.
// Needs the project's Python environment (skipped without it, unless ARENEON_REQUIRE_PYTHON_WORKER=1, which the typescript CI job sets).
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { activeFormatSample, engineSheetHashOf, goldenTeamVocabulary, resolveFormat } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { OPEN_SHEET_FORMAT } from "../../showdown-bridge/src/open-sheet-corpus.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATA, gen, json, loop, PYTHON, ROOT, SOURCE } from "./support/progress-run.ts";
import { engine, FORMAT } from "./support.ts";

type Tiny = { seeds: Record<string, unknown>; model: { encoder: Record<string, unknown> }; generation: Record<string, unknown> };
type Metrics = { sheet_cost: { blocks: number; play_ms: number; writer_ms: number; load_ms: number; total_ms: number; episodes: number; rebuilt_episodes: number }; sheet_blocks?: object; counts: { decisions: number } };
type Example = { opponent_sheet?: { source: { kind: string; hash: string } } };

describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")("a run on both sheet regimes, tiny and on CPU", () => {
  let dir: string;
  let belief: string;
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "areneon-sheet-regimes-"));
    belief = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, FORMAT).manifest }).features_hash;
  }, 240_000);
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  /** Two generations of a run with this share of closed self-play games; baseline games are always closed, so a run of open games plays none. */
  const run = (name: string, closed_share_ppm: number, baselines: boolean): string => {
    const tiny = activeFormatSample(json<Tiny>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
    const config = {
      ...tiny,
      seeds: { ...tiny.seeds, run_key: `sheet-regimes-${name}` },
      team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) },
      model: { ...tiny.model, encoder: { ...tiny.model.encoder, options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: belief } } } },
      generation: { ...tiny.generation, ...(baselines ? {} : { baseline_games: [] }) },
      sheet_regimes: { open_format: OPEN_SHEET_FORMAT, closed_share_ppm, open_only_generations: 0, closed_sheet_source: "belief" },
    };
    const file = join(dir, `${name}.json`);
    writeFileSync(file, JSON.stringify(config));
    loop("run", "--config", file, "--run-dir", join(dir, name), "--engine-data", DATA, "--generations", "2", "--node", process.execPath, "--worker-python", PYTHON);
    return join(dir, name);
  };
  const sources = (runDir: string, generation: number): string[] => {
    const lines = readFileSync(join(runDir, "generations", gen(generation), "stream.jsonl"), "utf8").split("\n").filter((line) => line !== "");
    return [...new Set(lines.map((line) => (JSON.parse(line) as Example).opponent_sheet).map((block) => `${block?.source.kind} ${block?.source.hash}`))].sort();
  };
  const weights = (runDir: string, generation: number): string[] =>
    ["preview", "battle"].map((role) => json<{ checkpoint_id: string }>(runDir, "generations", gen(generation), "records", `${role}.json`).checkpoint_id);

  const closed = (): string => `belief ${belief}`;
  const open = (): string => `engine-sheet ${engineSheetHashOf(belief)}`;

  it.each([
    { name: "mixed", share: 500_000, baselines: true, expected: () => [closed(), open()] },
    { name: "all-closed", share: 1_000_000, baselines: true, expected: () => [closed()] },
    { name: "all-open", share: 0, baselines: false, expected: () => [open()] },
  ])("$name: trains, reads its checkpoints back, plays and trains again", ({ name, share, baselines, expected }) => {
    const runDir = run(name, share, baselines);
    for (const generation of [1, 2]) expect(sources(runDir, generation)).toEqual(expected());
    // the run's metrics say what the blocks cost: one per decision, in games of both regimes, built in play and again for the stream (one process saves none)
    for (const generation of [1, 2]) {
      const { sheet_cost: cost, sheet_blocks, counts } = json<Metrics>(runDir, "metrics", `${gen(generation)}.json`);
      expect(sheet_blocks).toBeUndefined();
      expect(cost).toMatchObject({ blocks: counts.decisions, writer_ms: 0, rebuilt_episodes: cost.episodes });
      expect(Math.min(cost.episodes, cost.play_ms, cost.load_ms)).toBeGreaterThan(0);
      expect(cost.total_ms).toBe(cost.play_ms + cost.load_ms);
    }
    // each generation's training step gave new weights
    expect(new Set([0, 1, 2].flatMap((generation) => weights(runDir, generation))).size).toBe(6);
    // the provenance export reads every record of the run
    loop("provenance", "--run-dir", runDir, "--out", join(dir, `${name}.provenance`));
    expect(existsSync(join(dir, `${name}.provenance`))).toBe(true);
    expect(readdirSync(join(runDir, "generations")).sort()).toEqual([gen(0), gen(1), gen(2)]);
  }, 1_200_000);

  it("evaluates the mixed run's pair with closed and with open sheets", () => {
    const out = join(dir, "mixed.progress");
    loop("progress", "--run-dir", join(dir, "mixed"), "--engine-data", DATA, "--games", "2", "--record-games", "2", "--anchor-games", "2", "--generation", "2", "--team-sheets", "open", "--progress-dir", out, "--node", process.execPath, "--worker-python", PYTHON);
    const record = json<{ matches: { match_id: string; sheet?: { requests: number } }[]; games: { outcome: { kind: string } }[] }>(out, gen(2), "progress.json");
    expect(record.games.filter((game) => game.outcome.kind === "forfeit")).toEqual([]);
    expect(new Set(record.matches.map((match) => match.match_id.startsWith("open-")))).toEqual(new Set([true, false]));
    for (const match of record.matches) expect(match.sheet?.requests).toBeGreaterThan(0);
  }, 1_200_000);
});
