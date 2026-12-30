// A sheet-only generation played end to end through the command (#1315): two game processes, each leaving the sheet sidecar of its own
// Episodes in the shared scratch directory, write the same stream and generation.json as one process. The stand-in policy worker states
// the sheet source of the run.
import { chmodSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, engineDataHash, engineDataPath, readEngineDataAny, resolveFormat, runGenerationCli, type SheetFigures } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { trainingTeamPool } from "../../showdown-bridge/src/league-generation.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { writeCheckpoint } from "../../showdown-bridge/test/checkpoint-store.ts";
import { engine } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const FAKE = fileURLToPath(new URL("../../showdown-bridge/test/fake-policy-worker.ts", import.meta.url));
const SHARD = fileURLToPath(new URL("./sheet-shard-script.ts", import.meta.url));
const DATA = engineDataPath(GOLDEN_FORMAT);

let dir: string;
let PREVIEW = "";
let BATTLE = "";
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "areneon-cli-sheet-"));
  PREVIEW = writeCheckpoint(dir, "preview");
  BATTLE = writeCheckpoint(dir, "battle");
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const sourceHash = (): string => createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest }).features_hash;

function configFile(hash: string): string {
  const raw = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown>; seeds: Record<string, unknown>; model: { encoder: { options?: unknown } } };
  raw.seeds.run_key = "cli-sheet";
  raw.generation.games = 4;
  raw.generation.baseline_games = [];
  raw.generation.max_turns = 4;
  raw.model.encoder.options = { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hash } };
  const file = join(dir, "config.json");
  writeFileSync(file, JSON.stringify(raw));
  return file;
}

function wrapper(hash: string): string {
  const file = join(dir, "worker.sh");
  const data = engineDataHash(readEngineDataAny(JSON.parse(readFileSync(DATA, "utf8"))));
  const statement = JSON.stringify({ feature_set: "opponent-sheet/1", feature_set_hash: hash });
  writeFileSync(file, `#!/bin/sh\nFAKE_CHECKPOINTS='[{"role":"battle","checkpoint_id":"${BATTLE}"},{"role":"preview","checkpoint_id":"${PREVIEW}"}]' FAKE_OPPONENT_SHEET='${statement}' FAKE_ENGINE_DATA_HASH=${data} exec ${process.execPath} ${FAKE} ok\n`);
  chmodSync(file, 0o755);
  return file;
}

const flags = (config: string, out: string, hash: string, extra: string[]): string[] => [
  "--config", config, "--generation", "1", "--policy-id", `policy:${"a".repeat(64)}`, "--preview", PREVIEW, "--battle", BATTLE,
  "--run-dir", dir, "--engine-data", DATA, "--encoder-version", "fake-1", "--worker-python", wrapper(hash), "--out", out, ...extra,
];

describe("play-generation with a sheet source", () => {
  it("writes the same stream with two game processes (each leaving its sidecar) as with one process, and leaves no scratch behind", async () => {
    const hash = sourceHash();
    const config = configFile(hash);
    // The command makes its scratch under os.tmpdir(), which is shared with every test running at the same time (other files of the
    // same run have their own areneon-shards-* open): give this run a temp root of its own and scan only that.
    const root = mkdtempSync(join(dir, "tmp-"));
    const savedTmp = process.env.TMPDIR;
    process.env.TMPDIR = root;
    const scratch = (): string[] => readdirSync(root).filter((name) => name.startsWith("areneon-shards-")).sort();
    const before = scratch();
    const pool = (e: Parameters<typeof trainingTeamPool>[0], c: { generation: { excluded_abilities: readonly string[] } }) => trainingTeamPool(e, c.generation.excluded_abilities);
    const factory = (context: Parameters<typeof createBeliefFeatures>[0]) => createBeliefFeatures(context);
    const lone = join(dir, "one-process");
    const two = join(dir, "two-processes");
    const printed: Record<string, string[]> = { lone: [], two: [] };
    const to = (name: "lone" | "two") => (line: string) => void printed[name]?.push(line);
    try {
      expect(await runGenerationCli(flags(config, lone, hash, []), to("lone"), pool as never, undefined, undefined, factory)).toBe(0);
      expect(await runGenerationCli(flags(config, two, hash, ["--game-processes", "2"]), to("two"), pool as never, SHARD, undefined, factory)).toBe(0);
      expect(scratch()).toEqual(before);
    } finally {
      if (savedTmp === undefined) delete process.env.TMPDIR;
      else process.env.TMPDIR = savedTmp;
    }
    for (const name of ["stream.jsonl", "generation.json", "training-set.json"]) expect(readFileSync(join(two, name), "utf8"), name).toBe(readFileSync(join(lone, name), "utf8"));
    const stream = readFileSync(join(two, "stream.jsonl"), "utf8");
    expect(stream).toContain("opponent_sheet");
    // What the blocks cost is printed after the summary line, once. Every decision's block was built in play, whichever process played it. One process keeps
    // no blocks for the stream and builds them all again; with two, each Episode's saved file is read back and none is rebuilt.
    const cost = (name: "lone" | "two"): SheetFigures => {
      const found = (printed[name] as string[]).map((line) => JSON.parse(line) as { sheet_cost?: SheetFigures; examples?: number });
      expect(found.findIndex((line) => line.examples !== undefined)).toBe(0);
      expect(found.filter((line) => line.sheet_cost !== undefined)).toHaveLength(1);
      return found.find((line) => line.sheet_cost !== undefined)?.sheet_cost as SheetFigures;
    };
    const blocks = stream.trimEnd().split("\n").length;
    const episodes = 8; // four games of self-play, both seats
    expect(cost("lone")).toEqual({ blocks, play_ms: expect.any(Number), load_ms: expect.any(Number), episodes, rebuilt_episodes: episodes });
    expect(cost("two")).toEqual({ blocks, play_ms: expect.any(Number), load_ms: expect.any(Number), episodes, rebuilt_episodes: 0 });
    for (const name of ["lone", "two"] as const) expect(cost(name).play_ms, name).toBeGreaterThan(0);
    expect(cost("lone").load_ms).toBeGreaterThan(cost("two").load_ms);
  }, 1_200_000);
});
