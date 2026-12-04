import { goldenTeamVocabulary, loadEngine, loadRulesSnapshot } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { datasetHash, readDataset } from "../src/dataset-reader.ts";
import { loadFixtureInputs } from "../src/fixtures.ts";
import { datasetPoolDetail } from "../src/loop-pool.ts";
import { sha256Jcs, type Json } from "@areneon/differential";
import { ADMISSION_FLOOR, freshSpec, recordFreshShard, seatPoolHash, NATIVE_SEAT_FORMAT, readSeatAdmission, seatDifferences, seatFresh, type SeatAdmission, SeatAdmissionError } from "../src/native-seat-admission.ts";

const BACKEND = "a".repeat(40);
const PROBE = "b".repeat(40);

function record(over: Partial<SeatAdmission> = {}): SeatAdmission {
  return {
    schema_version: 1, kind: "native-seat-admission", rule: "admission/1", policy_id: "damage-aware@v3",
    backend: { kind: "native-damage-aware", backend_format: NATIVE_SEAT_FORMAT, backend_commit: BACKEND, probe_commit: PROBE },
    fresh: seatFresh(BACKEND, "c".repeat(64)), games: 10, decisions: ADMISSION_FLOOR, scored_decisions: 5,
    choice_differences: 0, count_differences: 0, query_sequence_differences: 0, structure_differences: 0, examples: [],
    queries: { compared: 5, abstained: 1, differing: 0, differing_key_hashes: [] },
    routing: { native: 5, unadmitted: 0, abstained: {} }, shadow: { rate_ppm: 10_000, sampled: 3, equal: 3, differences: 0, reference_errors: 0 },
    min_decisions: ADMISSION_FLOOR, admitted: true, ...over,
  };
}
const line = (r: SeatAdmission, hash?: string) => `${JSON.stringify({ record: r, record_hash: hash ?? sha256Jcs(r as unknown as Json) })}\n`;
const expected = { backend_commit: BACKEND, probe_commit: PROBE };

describe("the native seat admission record", () => {
  it("is the backend version's own fresh draw", () => {
    expect(seatFresh(BACKEND, "x").seed).not.toBe(seatFresh("c".repeat(40), "x").seed);
    expect(() => seatFresh("short", "x")).toThrow(SeatAdmissionError);
  });
  it("admits a record with zero differences and the floor", () => {
    expect(readSeatAdmission(line(record()), expected).admitted).toBe(true);
  });
  it("accepts a smoke run as not admitted and refuses a wrong verdict", () => {
    expect(readSeatAdmission(line(record({ decisions: 200, min_decisions: 200, admitted: false })), expected).admitted).toBe(false);
    expect(() => readSeatAdmission(line(record({ decisions: 200, min_decisions: 200, admitted: true })), expected)).toThrow(/verdict/);
    const bad = record({ choice_differences: 1, admitted: false });
    expect(seatDifferences(bad)).toBe(1);
    expect(readSeatAdmission(line(bad), expected).admitted).toBe(false);
  });
  it("refuses a changed hash, another version, another fresh draw, another rule, and many lines", () => {
    expect(() => readSeatAdmission(line(record(), "0".repeat(64)), expected)).toThrow(/hash/);
    expect(() => readSeatAdmission(line(record()), { ...expected, backend_commit: "c".repeat(40) })).toThrow(/version/);
    expect(() => readSeatAdmission(line(record({ fresh: seatFresh("c".repeat(40), "x") })), expected)).toThrow(/fresh/);
    expect(() => readSeatAdmission(line(record({ rule: "other" as never })), expected)).toThrow(/another backend/);
    expect(() => readSeatAdmission(line(record()) + line(record()), expected)).toThrow(/one line/);
    expect(() => readSeatAdmission(line(record({ decisions: -1 })), expected)).toThrow(/negative/);
  });
});

describe("the fresh corpus", () => {
  const engine = loadEngine();
  const FORMAT = "gen9championsvgc2026regmc";
  const dir = new URL("../../../fixtures/teams/gen9championsvgc2026regmc/datasets/fixtures-v1/", import.meta.url).pathname;
  const dataset = readDataset(dir, loadFixtureInputs(engine, FORMAT, dir));
  const pool = datasetPoolDetail(engine, { format_id: FORMAT, team_dataset: { path: dir, dataset_hash: datasetHash(dataset) }, generation: { excluded_abilities: ["Illusion"] } } as never).pool;
  const options = { engine, vocabulary: goldenTeamVocabulary(engine), snapshot: loadRulesSnapshot(engine.commit), pool, backend_commit: BACKEND, decisions: 5, max_turns: 100 };

  it("is a function of the backend version and the pool alone", () => {
    const seed = seatFresh(BACKEND, seatPoolHash(pool)).seed;
    expect(freshSpec(pool, seed, 3)).toEqual(freshSpec(pool, seed, 3));
    expect(freshSpec(pool, seed, 0).seat).toBe("p1");
    expect(freshSpec(pool, seed, 1).seat).toBe("p2");
    expect(freshSpec(pool, seed, 2).opponent).not.toBe(freshSpec(pool, seed, 0).opponent);
  });

  it("records shards that tile the battles and replay byte for byte", async () => {
    const a = await recordFreshShard({ ...options, shard: { index: 0, of: 2 } });
    const again = await recordFreshShard({ ...options, shard: { index: 0, of: 2 } });
    const b = await recordFreshShard({ ...options, shard: { index: 1, of: 2 } });
    expect(JSON.stringify(a)).toBe(JSON.stringify(again));
    expect(a.fresh).toEqual(b.fresh);
    expect(a.games[0]?.battle).toBe("f0");
    expect(b.games[0]?.battle).toBe("f1");
    expect(a.games.reduce((n, g) => n + g.decisions.length, 0)).toBeGreaterThanOrEqual(5);
    expect(Object.keys(a.probe).length).toBeGreaterThan(0);
    await expect(recordFreshShard({ ...options, shard: { index: 2, of: 2 } })).rejects.toThrow(SeatAdmissionError);
  }, 120_000);
});
