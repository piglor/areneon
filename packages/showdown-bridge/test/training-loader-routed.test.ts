// TrainingSet.routed_behaviour_policy_id (ADR-032 section 4, #1584): the second behaviour id of a native generation.
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { jcs, type Json } from "../src/canonical-json.ts";
import { goldenBattle, syntheticTeam } from "../src/golden.ts";
import { type BattleRecord, type Episode, episodeFromRecord, episodeHash, loadEngine, loadTrainingSet, nodeSha256, readTrainingSet, stampTeam, writeStoredTrainingStream, writeTrainingStream } from "../src/index.ts";
import { ownSeat } from "../src/league-generation.ts";
import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { teamFixtures } from "../src/team-fixtures.ts";

const teamFx = teamFixtures(ACTIVE_FORMAT);

const KNOWN = teamFx.syntheticHashes(loadEngine(), syntheticTeam());
const team = stampTeam(syntheticTeam() as PrivateTeamSpec["team"], KNOWN);
const PRIMARY = "policy:primary";
const ROUTED = "policy:routed";
const digest = (value: unknown) => createHash("sha256").update(jcs(value as Json)).digest("hex");

let record: BattleRecord;
const seat = (player: "p1" | "p2", id: string): Promise<Episode> =>
  episodeFromRecord(record, player, { team, opponent_team: team, known_synthetic: KNOWN, behaviour_policy_id: id, collection: { kind: "league", run_id: "league-1", seed: record.seed, opponent_policy_id: "first-legal" } });
beforeAll(async () => {
  record = await goldenBattle(loadEngine());
});
const load = (episodes: unknown[], extra: { routed_behaviour_policy_id?: string } = {}, behaviour_policy_id = PRIMARY) =>
  loadTrainingSet({ episodes, evaluation_manifests: [], known_synthetic: KNOWN, behaviour_policy_id, ...extra });

describe("a TrainingSet without a routed id is unchanged", () => {
  it("has no routed key and keeps its pinned digests (computed before the field existed)", async () => {
    const { set } = await load([await seat("p1", "first-legal"), await seat("p2", "first-legal")], {}, "first-legal");
    expect(Object.keys(set)).not.toContain("routed_behaviour_policy_id");
    expect(set.stream_sha256).toBe("a6d4b3e6c5003bdcec97858f974c46f61db37dff234579448b066c2600fc4cf7");
    expect(digest(set)).toBe("2b884caab1dc0ac60daaacec9e32aeace7cf1f4916c3d447ca57fd2e87213f22");
  });
});

describe("loadTrainingSet with a routed id", () => {
  it("trains both ids' seats and records the routed id; the examples carry neither id", async () => {
    const p1 = await seat("p1", PRIMARY);
    const p2 = await seat("p2", ROUTED);
    const { set, stream } = await load([p1, p2], { routed_behaviour_policy_id: ROUTED });
    expect(set.behaviour_policy_id).toBe(PRIMARY);
    expect(set.routed_behaviour_policy_id).toBe(ROUTED);
    expect(set.episode_hashes).toHaveLength(2);
    expect(readTrainingSet(set)).toEqual(set);
    // The ids only gate which Episodes train: the same Episodes under one id give the same examples (an Episode's hash, and so the
    // line's `episode_hash` and the stream order, cover its own id: that key is left out and the lines sorted).
    const one = await load([await seat("p1", PRIMARY), await seat("p2", PRIMARY)]);
    const bare = (text: string) => text.split("\n").filter(Boolean).map((line) => JSON.stringify({ ...(JSON.parse(line) as Record<string, unknown>), episode_hash: 0 })).sort();
    expect(bare(stream)).toEqual(bare(one.stream));
    expect(stream).not.toContain(ROUTED);
    // An Episode of the routed id alone is refused without the field.
    await expect(load([p1, p2])).rejects.toThrow(/was played by policy:routed, not policy:primary/);
  });

  it("refuses an Episode under a third id", async () => {
    await expect(load([await seat("p1", PRIMARY), await seat("p2", "policy:third")], { routed_behaviour_policy_id: ROUTED })).rejects.toThrow(/policy:third, not policy:primary or policy:routed/);
  });

  it("refuses an empty routed id, which would write a schema-invalid set", async () => {
    await expect(load([await seat("p1", PRIMARY)], { routed_behaviour_policy_id: "" })).rejects.toThrow(/routed_behaviour_policy_id must not be empty/);
  });

  it("refuses a routed id equal to the primary", async () => {
    await expect(load([await seat("p1", PRIMARY)], { routed_behaviour_policy_id: PRIMARY })).rejects.toThrow(/routed_behaviour_policy_id must differ/);
  });

  it("writes the same set through the streaming and the stored paths", async () => {
    const p1 = await seat("p1", PRIMARY);
    const p2 = await seat("p2", ROUTED);
    const dir = mkdtempSync(join(tmpdir(), "routed-"));
    try {
      const reference = await writeTrainingStream({ episodes: [p1, p2], evaluation_manifests: [], known_synthetic: KNOWN, behaviour_policy_id: PRIMARY, routed_behaviour_policy_id: ROUTED }, { path: join(dir, "a.jsonl") });
      const files = [];
      for (const episode of [p1, p2]) {
        const hash = await episodeHash(episode, nodeSha256);
        const path = join(dir, `${hash}.json`);
        writeFileSync(path, jcs(episode as unknown as Json));
        files.push({ hash, path });
      }
      const stored = await writeStoredTrainingStream({ episodes: files, evaluation_manifests: [], known_synthetic: KNOWN, behaviour_policy_id: PRIMARY, routed_behaviour_policy_id: ROUTED }, { path: join(dir, "b.jsonl") });
      expect(stored).toEqual(reference);
      expect(stored.routed_behaviour_policy_id).toBe(ROUTED);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("readTrainingSet rules for the routed id", () => {
  let base: Record<string, unknown>;
  beforeAll(async () => {
    base = { ...(await load([await seat("p1", PRIMARY)])).set, routed_behaviour_policy_id: ROUTED };
  });
  afterAll(() => undefined);
  it("reads a set that carries it", () => {
    expect(readTrainingSet(base).routed_behaviour_policy_id).toBe(ROUTED);
  });
  it("refuses an empty id, an id equal to the primary, and one without learner_ready or without the primary", () => {
    expect(() => readTrainingSet({ ...base, routed_behaviour_policy_id: "" })).toThrow("invalid TrainingSet");
    expect(() => readTrainingSet({ ...base, routed_behaviour_policy_id: PRIMARY })).toThrow("routed_behaviour_policy_id must differ");
    const { learner_ready: _ready, ...notReady } = base;
    expect(() => readTrainingSet(notReady)).toThrow("routed_behaviour_policy_id needs learner_ready");
    const { behaviour_policy_id: _id, ...unnamed } = base;
    expect(() => readTrainingSet(unnamed)).toThrow("must name its behaviour_policy_id");
    const { learner_ready: _r2, behaviour_policy_id: _i2, ...neither } = base;
    expect(() => readTrainingSet(neither)).toThrow("routed_behaviour_policy_id needs learner_ready");
  });
});

describe("the generation's seat filter", () => {
  it("accepts the primary id, and the routed one only when the generation names it", () => {
    expect(ownSeat(PRIMARY, PRIMARY)).toBe(true);
    expect(ownSeat(ROUTED, PRIMARY)).toBe(false);
    expect(ownSeat(ROUTED, PRIMARY, ROUTED)).toBe(true);
    expect(ownSeat("random-legal@v1", PRIMARY, ROUTED)).toBe(false);
  });
});
