// One verification of each stored Episode: the read of its persisted bytes (`readEpisodeObserved`) is the only one, and its
// output (the Episode and the observations the check built) is what the training pass and a later consumer use.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

const seen = vi.hoisted(() => ({ ownTeamChecks: 0 }));
vi.mock("../src/own-team-stats.ts", async (original) => {
  const real = await original<typeof import("../src/own-team-stats.ts")>();
  return { ...real, assertOwnTeamStats: (...args: Parameters<typeof real.assertOwnTeamStats>) => (seen.ownTeamChecks++, real.assertOwnTeamStats(...args)) };
});

import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import { jcs, type Json } from "../src/canonical-json.ts";
import { goldenBattle, syntheticFixtureHashes, syntheticTeam } from "../src/golden.ts";
import { type BattleRecord, type Episode, episodeFromRecord, episodeHash, loadEngine, nodeSha256, stampTeam, TrainingLoaderError, writeStoredTrainingStream } from "../src/index.ts";

const KNOWN = syntheticFixtureHashes(loadEngine());
const team = stampTeam(syntheticTeam() as PrivateTeamSpec["team"], KNOWN);
const POLICY = "first-legal";
let p1: Episode;
let p2: Episode;
let dir: string;
beforeAll(async () => {
  const record: BattleRecord = await goldenBattle(loadEngine());
  const write = (player: "p1" | "p2") =>
    episodeFromRecord(record, player, { team, opponent_team: team, known_synthetic: KNOWN, behaviour_policy_id: POLICY, collection: { kind: "league", run_id: "league-1", seed: record.seed, opponent_policy_id: POLICY } });
  p1 = await write("p1");
  p2 = await write("p2");
  dir = mkdtempSync(join(tmpdir(), "areneon-verify-once-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const store = async (episode: Episode): Promise<{ hash: string; path: string }> => {
  const hash = await episodeHash(episode, nodeSha256);
  const path = join(dir, `${hash}.json`);
  writeFileSync(path, `${jcs(episode as unknown as Json)}\n`);
  return { hash, path };
};
const input = (episodes: { hash: string; path: string }[]) => ({ episodes, evaluation_manifests: [], known_synthetic: KNOWN, behaviour_policy_id: POLICY });

describe("the one verification of a stored Episode", () => {
  it("is made once per file, and its output is kept for the hashes asked for, not for the others", async () => {
    const [a, b] = [await store(p1), await store(p2)];
    const into = new Map();
    const before = seen.ownTeamChecks;
    await writeStoredTrainingStream({ ...input([a, b]), retain: { hashes: new Set([a.hash]), into } }, { path: join(dir, "kept.jsonl") });
    expect(seen.ownTeamChecks - before).toBe(2);
    expect([...into.keys()]).toEqual([a.hash]);
    expect(into.get(a.hash).episode).toEqual(p1);
    expect(into.get(a.hash).observations).toHaveLength(p1.decisions.length);
  });

  it("changes no byte of the stream or the TrainingSet", async () => {
    const [a, b] = [await store(p1), await store(p2)];
    const plain = await writeStoredTrainingStream(input([a, b]), { path: join(dir, "plain.jsonl") });
    const kept = await writeStoredTrainingStream({ ...input([a, b]), retain: { hashes: new Set([a.hash, b.hash]), into: new Map() } }, { path: join(dir, "retained.jsonl") });
    expect(kept).toEqual(plain);
    expect(readFileSync(join(dir, "retained.jsonl"), "utf8")).toBe(readFileSync(join(dir, "plain.jsonl"), "utf8"));
  });

  it("builds, without the read-back, the very Episode the read-back returns (the same bytes)", async () => {
    const record = await goldenBattle(loadEngine());
    const options = { team, opponent_team: team, known_synthetic: KNOWN, behaviour_policy_id: POLICY, collection: { kind: "league", run_id: "league-1", seed: record.seed, opponent_policy_id: POLICY } } as const;
    const bare = await episodeFromRecord(record, "p1", options, { verify: false });
    expect(jcs(bare as unknown as Json)).toBe(jcs(p1 as unknown as Json));
  });

  it("still refuses a file changed by one byte after it was written, before training uses it, and keeps nothing of it", async () => {
    const a = await store(p1);
    const text = readFileSync(a.path, "utf8");
    const at = text.indexOf("|switch|");
    expect(at).toBeGreaterThan(0);
    const changed = `${text.slice(0, at)}|Switch|${text.slice(at + "|switch|".length)}`;
    expect(changed).toHaveLength(text.length);
    const tampered = join(dir, "tampered.json");
    writeFileSync(tampered, changed);
    const into = new Map();
    await expect(writeStoredTrainingStream({ ...input([{ hash: a.hash, path: tampered }]), retain: { hashes: new Set([a.hash]), into } }, { path: join(dir, "t.jsonl") })).rejects.toThrow(TrainingLoaderError);
    expect(into.size).toBe(0);
  });

  it("still refuses an opponent's hidden line planted in the persisted channel, though the file is named by its own hash", async () => {
    const planted = structuredClone(p1);
    planted.channel = [...planted.channel.slice(0, 30), "|split|p2", ...planted.channel.slice(30)] as Episode["channel"];
    const a = await store(planted);
    const into = new Map();
    await expect(writeStoredTrainingStream({ ...input([a]), retain: { hashes: new Set([a.hash]), into } }, { path: join(dir, "p.jsonl") })).rejects.toThrow(/a line only the opponent may see/);
    expect(into.size).toBe(0);
  });
});
