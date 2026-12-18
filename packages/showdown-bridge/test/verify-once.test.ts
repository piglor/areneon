// One verification of each stored Episode: the read of its persisted bytes (`readEpisodeObserved`) is the only one, and its
// output (the Episode and the observations the check built) is what the training pass and a later consumer use.
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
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
import { goldenBattle, syntheticTeam } from "../src/golden.ts";
import { type BattleRecord, type Episode, episodeFromRecord, episodeHash, loadEngine, nodeSha256, spoolExamples, stampTeam, TrainingLoaderError, writeStoredTrainingStream } from "../src/index.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { teamFixtures } from "../src/team-fixtures.ts";

const teamFx = teamFixtures(ACTIVE_FORMAT);

const KNOWN = teamFx.syntheticHashes(loadEngine(), syntheticTeam());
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
  it("is made once per file of a stored training pass", async () => {
    const [a, b] = [await store(p1), await store(p2)];
    const before = seen.ownTeamChecks;
    await writeStoredTrainingStream(input([a, b]), { path: join(dir, "kept.jsonl") });
    expect(seen.ownTeamChecks - before).toBe(2);
  });

  it("builds, without the read-back, the very Episode the read-back returns (the same bytes)", async () => {
    const record = await goldenBattle(loadEngine());
    const options = { team, opponent_team: team, known_synthetic: KNOWN, behaviour_policy_id: POLICY, collection: { kind: "league", run_id: "league-1", seed: record.seed, opponent_policy_id: POLICY } } as const;
    const bare = await episodeFromRecord(record, "p1", options, { verify: false });
    expect(jcs(bare as unknown as Json)).toBe(jcs(p1 as unknown as Json));
  });

  it("still refuses a file changed by one byte after it was written, before training uses it", async () => {
    const a = await store(p1);
    const text = readFileSync(a.path, "utf8");
    const at = text.indexOf("|switch|");
    expect(at).toBeGreaterThan(0);
    const changed = `${text.slice(0, at)}|Switch|${text.slice(at + "|switch|".length)}`;
    expect(changed).toHaveLength(text.length);
    const tampered = join(dir, "tampered.json");
    writeFileSync(tampered, changed);
    await expect(writeStoredTrainingStream(input([{ hash: a.hash, path: tampered }]), { path: join(dir, "t.jsonl") })).rejects.toThrow(TrainingLoaderError);
  });

  it("still refuses an opponent's hidden line planted in the persisted channel, though the file is named by its own hash", async () => {
    const planted = structuredClone(p1);
    planted.channel = [...planted.channel.slice(0, 30), "|split|p2", ...planted.channel.slice(30)] as Episode["channel"];
    const a = await store(planted);
    await expect(writeStoredTrainingStream(input([a]), { path: join(dir, "p.jsonl") })).rejects.toThrow(/a line only the opponent may see/);
  });

  describe("a spool file is trusted only for what it was made for", () => {
    const setup = { known_synthetic: KNOWN, behaviour_policy_id: POLICY };
    const spoolOf = async (episode: Episode, into: string, as?: string, made: { known_synthetic: typeof KNOWN; behaviour_policy_id: string; routed_behaviour_policy_id?: string } = setup): Promise<string> => {
      const hash = await episodeHash(episode, nodeSha256);
      await spoolExamples({ episode, observations: undefined }, hash, made, {}, join(into, `${as ?? hash}.jsonl`));
      return hash;
    };

    it("refuses another Episode's spool, one made for another training setup, and one with no header", async () => {
      const a = await store(p1);
      const b = await store(p2);
      const base = mkdtempSync(join(tmpdir(), "areneon-spool-"));
      try {
        const foreign = join(base, "foreign");
        mkdirSync(foreign);
        await spoolOf(p2, foreign, a.hash);
        const other = join(base, "other");
        mkdirSync(other);
        await spoolOf(p1, other, undefined, { ...setup, routed_behaviour_policy_id: "another" });
        const bare = join(base, "bare");
        mkdirSync(bare);
        const hash = await spoolOf(p1, bare);
        const lines = readFileSync(join(bare, `${hash}.jsonl`), "utf8").split("\n").slice(1).join("\n");
        writeFileSync(join(bare, `${hash}.jsonl`), lines);
        const planted = join(base, "planted");
        mkdirSync(planted);
        await spoolOf(p1, planted);
        writeFileSync(join(planted, `${a.hash}.jsonl`), readFileSync(join(planted, `${a.hash}.jsonl`), "utf8").replace(`"episode_hash":"${a.hash}"`, `"episode_hash":"${b.hash}"`));
        for (const spool of [foreign, other, bare, planted]) {
          await expect(writeStoredTrainingStream({ ...input([a]), spool }, { path: join(dir, "s.jsonl") })).rejects.toThrow(/spooled Episode/);
        }
      } finally {
        rmSync(base, { recursive: true, force: true });
      }
    });

    it("makes the same stream bytes with spooled and file-read Episodes interleaved in hash order", async () => {
      const again = (episode: Episode): Episode => {
        const copy = structuredClone(episode);
        (copy.provenance.collection as { run_id: string }).run_id = "league-2";
        return copy;
      };
      const all = [p1, p2, again(p1), again(p2)];
      const stored = await Promise.all(all.map((episode) => store(episode)));
      const ordered = [...stored].sort((x, y) => (x.hash < y.hash ? -1 : 1));
      const base = mkdtempSync(join(tmpdir(), "areneon-mixed-"));
      try {
        for (const [index, episode] of all.entries()) if ((ordered.findIndex((o) => o.hash === (stored[index] as { hash: string }).hash) % 2) === 0) await spoolOf(episode, base);
        expect(readdirSync(base)).toHaveLength(2);
        const plain = await writeStoredTrainingStream(input(stored), { path: join(dir, "plain-mixed.jsonl") });
        const mixed = await writeStoredTrainingStream({ ...input(stored), spool: base }, { path: join(dir, "mixed.jsonl") });
        expect(mixed).toEqual(plain);
        expect(readFileSync(join(dir, "mixed.jsonl"), "utf8")).toBe(readFileSync(join(dir, "plain-mixed.jsonl"), "utf8"));
      } finally {
        rmSync(base, { recursive: true, force: true });
      }
    });
  });
});
