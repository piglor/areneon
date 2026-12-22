// A `--session` with an opponent sheet source: the feature and sheet setups are built again for each later generation (about 65 ms for a
// sheet source, 3 ms for a candidate feature set, against minutes of play), so no generation shares a port's state with another. The
// belief ports are counted: generation 2 calls them again, and the shared team pool is the same bytes after three generations.
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, engineDataHash, engineDataPath, readEngineDataAny, resolveFormat, runGenerationCli } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { trainingTeamPool } from "../../showdown-bridge/src/league-generation.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { engine } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const FAKE = fileURLToPath(new URL("../../showdown-bridge/test/fake-policy-worker.ts", import.meta.url));
const DATA = engineDataPath(GOLDEN_FORMAT);

let dir: string;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "areneon-session-setup-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("play-generation --session with a sheet source", () => {
  it("builds the setups again for generation 2, and leaves the shared team pool as it was after three generations", async () => {
    const hash = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest }).features_hash;
    const raw = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown>; seeds: Record<string, unknown>; model: { encoder: { options?: unknown } } };
    raw.seeds.run_key = "session-setup";
    raw.generation.games = 2;
    raw.generation.baseline_games = [];
    raw.generation.max_turns = 3;
    raw.model.encoder.options = { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hash } };
    const config = join(dir, "config.json");
    writeFileSync(config, JSON.stringify(raw));
    // A checkpoint store the generations read their served weights from.
    const { writeCheckpoint } = await import("../../showdown-bridge/test/checkpoint-store.ts");
    const preview = writeCheckpoint(dir, "preview");
    const battle = writeCheckpoint(dir, "battle");
    const data = engineDataHash(readEngineDataAny(JSON.parse(readFileSync(DATA, "utf8"))));
    const worker = join(dir, "worker.sh");
    const statement = JSON.stringify({ feature_set: "opponent-sheet/1", feature_set_hash: hash });
    writeFileSync(worker, `#!/bin/sh\nFAKE_CHECKPOINTS='[{"role":"battle","checkpoint_id":"${battle}"},{"role":"preview","checkpoint_id":"${preview}"}]' FAKE_OPPONENT_SHEET='${statement}' FAKE_ENGINE_DATA_HASH=${data} exec ${process.execPath} ${FAKE} ok\n`);
    chmodSync(worker, 0o755);

    let calls = 0;
    const factory = (context: Parameters<typeof createBeliefFeatures>[0]) => (calls++, createBeliefFeatures(context));
    const worlds = { calls: 0 };
    const beliefWorlds = (() => (worlds.calls++, undefined as never)) as never;
    let pool: ReturnType<typeof trainingTeamPool> | undefined;
    let before = "";
    const digest = (found: NonNullable<typeof pool>): string => createHash("sha256").update(JSON.stringify({ hashes: found.hashes, teams: found.teams })).digest("hex");
    const source = (e: Parameters<typeof trainingTeamPool>[0], c: { generation: { excluded_abilities: readonly string[] } }) => {
      pool = trainingTeamPool(e, c.generation.excluded_abilities);
      before = digest(pool);
      return pool;
    };
    const request = (generation: number): string => JSON.stringify({ kind: "generation", generation, preview, battle, policy_id: `policy:${"a".repeat(64)}`, out: join(dir, `g${generation}`) });
    const seen: number[] = [];
    const lines = (async function* () {
      for (const generation of [1, 2, 3]) yield request(generation);
    })();
    const argv = ["--config", config, "--run-dir", dir, "--engine-data", DATA, "--encoder-version", "fake-1", "--worker-python", worker, "--session"];
    const code = await runGenerationCli(argv, (line) => (line.includes("generation_end") ? void seen.push(calls) : undefined), source as never, undefined, beliefWorlds, factory, undefined, undefined, lines);
    expect(code).toBe(0);
    expect(seen).toHaveLength(3);
    // The run's open built the first setup; each later generation built its own: the port is called again.
    expect(seen[1]).toBeGreaterThan(seen[0] as number);
    expect((seen[2] as number) - (seen[1] as number)).toBe((seen[1] as number) - (seen[0] as number));
    expect(worlds.calls).toBe(0); // this config names no belief worlds: the port is never called, in any generation
    expect(digest(pool as NonNullable<typeof pool>)).toBe(before);
  }, 1_200_000);
});
