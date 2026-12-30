import { createHash } from "node:crypto";
import { appendFileSync, cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { ACTIVE_FORMAT, goldenTeamVocabulary, loadEngine, loadRulesSnapshot, nativeLedgerPath, teamFixtures } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { datasetHash, readDataset } from "../src/dataset-reader.ts";
import { loadFixtureInputs } from "../src/fixtures.ts";
import { datasetPoolDetail } from "../src/loop-pool.ts";
import { sha256Jcs, type Json } from "@areneon/differential";
import { jcs } from "@areneon/showdown-bridge";
import { ADMISSION_FLOOR, freshSpec, recordFreshShard, shardText, seatPoolHash, NATIVE_SEAT_FORMAT, readSeatAdmission, seatDifferences, seatFresh, seatTableFiles, seatTablesSha256, type SeatAdmission, SeatAdmissionError } from "../src/differential-native-seat.ts";

const BACKEND = "a".repeat(40);
const LEDGER = readFileSync(new URL(`../../../${nativeLedgerPath(ACTIVE_FORMAT, "probe-ledger")}`, import.meta.url), "utf8");
const header = (JSON.parse(LEDGER.split("\n")[0] as string) as { header: { backend: { backend_commit: string }; showdown_commit: string } }).header;
const PROBE = header.backend.backend_commit;
const ENGINE = header.showdown_commit;
const sha = (text: string) => createHash("sha256").update(text).digest("hex");

function record(over: Partial<SeatAdmission> = {}): SeatAdmission {
  return {
    schema_version: 1, kind: "native-seat-admission", rule: "admission/1", policy_id: "damage-aware@v3",
    backend: { kind: "native-damage-aware", backend_format: NATIVE_SEAT_FORMAT, backend_commit: BACKEND, probe_commit: PROBE },
    ledger_sha256: sha(LEDGER), showdown_commit: ENGINE,
    fresh: seatFresh(BACKEND, "c".repeat(64)), games: 10, decisions: ADMISSION_FLOOR, scored_decisions: 5,
    choice_differences: 0, count_differences: 0, query_sequence_differences: 0, structure_differences: 0, examples: [],
    queries: { compared: 5, abstained: 1, differing: 0, differing_key_hashes: [] },
    routing: { native: 5, unadmitted: 2, abstained: { "move:x": 1 } }, shadow: { rate_ppm: 10_000, sampled: 3, equal: 3, differences: 0, reference_errors: 0 },
    min_decisions: ADMISSION_FLOOR, admitted: true, ...over,
  };
}
const line = (r: SeatAdmission, hash?: string) => `${JSON.stringify({ record: r, record_hash: hash ?? sha256Jcs(r as unknown as Json) })}\n`;
const expected = { backend_commit: BACKEND, probe_commit: PROBE, showdown_commit: ENGINE, ledger: LEDGER };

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
  it("is not admitted unless the native probe took part", () => {
    const refused = (over: Partial<SeatAdmission>) => expect(readSeatAdmission(line(record({ ...over, admitted: false })), expected).admitted).toBe(false);
    refused({ queries: { compared: 0, abstained: 1, differing: 0, differing_key_hashes: [] } });
    refused({ routing: { native: 0, unadmitted: 2, abstained: { "move:x": 1 } } });
    refused({ shadow: { rate_ppm: 10_000, sampled: 0, equal: 0, differences: 0, reference_errors: 0 } });
    // under half answered natively; a probe that never started
    refused({ routing: { native: 1, unadmitted: 0, abstained: { "move:x": 5 } } });
    refused({ routing: { native: 500, unadmitted: 0, abstained: { "native:process": 6 } } });
    // each of them claimed admitted is a wrong verdict
    expect(() => readSeatAdmission(line(record({ routing: { native: 0, unadmitted: 2, abstained: {} } })), expected)).toThrow(/verdict/);
    expect(() => readSeatAdmission(line(record({ shadow: { rate_ppm: 10_000, sampled: 0, equal: 0, differences: 0, reference_errors: 0 } })), expected)).toThrow(/verdict/);
    expect(() => readSeatAdmission(line(record({ queries: { compared: 0, abstained: 0, differing: 0, differing_key_hashes: [] } })), expected)).toThrow(/verdict/);
    // exactly at the shares: half answered, 1% failures
    expect(readSeatAdmission(line(record({ routing: { native: 5, unadmitted: 0, abstained: { "move:x": 5 } } })), expected).admitted).toBe(true);
    expect(readSeatAdmission(line(record({ routing: { native: 990, unadmitted: 0, abstained: { "native:process": 10 } } })), expected).admitted).toBe(true);
  });
  it("binds the ledger it was made under, and the ledger must verify", () => {
    expect(() => readSeatAdmission(line(record()), { ...expected, ledger: `${LEDGER}\n` })).toThrow(/another ledger/);
    expect(() => readSeatAdmission(line(record()), { ...expected, showdown_commit: "9".repeat(40) })).toThrow(/version/);
    // a record made under an engine form table is for a run holding that table, and a record without one for a run without it
    expect(() => readSeatAdmission(line(record({ form_table_sha256: sha("{}") })), expected)).toThrow(/form table/);
    expect(() => readSeatAdmission(line(record()), { ...expected, form_table: "{}" })).toThrow(/form table/);
    expect(readSeatAdmission(line(record({ form_table_sha256: sha("{}") })), { ...expected, form_table: "{}" }).admitted).toBe(true);
    // a doctored ledger (an entity's admitted flag flipped) with a record made under it
    const doctored = LEDGER.replace('{"entity":{"admitted":true,', '{"entity":{"admitted":false,');
    expect(doctored).not.toBe(LEDGER);
    expect(() => readSeatAdmission(line(record({ ledger_sha256: sha(doctored) })), { ...expected, ledger: doctored })).toThrow(/does not verify/);
    // a ledger for another pinned engine
    expect(() => readSeatAdmission(line(record({ showdown_commit: "9".repeat(40) })), { ...expected, showdown_commit: "9".repeat(40) })).toThrow(/does not verify/);
  });
  it("names the tables the seat read: other tables are refused, and a record from before it named them stays readable", () => {
    const [own, other] = ["d".repeat(64), "e".repeat(64)];
    const naming = line(record({ seat_tables_sha256: own }));
    expect(readSeatAdmission(naming, { ...expected, seat_tables: own }).admitted).toBe(true);
    expect(() => readSeatAdmission(naming, { ...expected, seat_tables: other })).toThrow(/other seat tables/);
    expect(() => readSeatAdmission(naming, expected)).toThrow(/other seat tables/);
    expect(() => readSeatAdmission(line(record({ seat_tables_sha256: null as never })), { ...expected, seat_tables: own })).toThrow(/other seat tables/);
    expect(readSeatAdmission(line(record()), { ...expected, seat_tables: own })).toEqual(record());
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

describe("the hash of the seat's tables", () => {
  it("changes with one byte of any table, and with nothing else", () => {
    const root = new URL("../../..", import.meta.url).pathname;
    const files = Object.entries(seatTableFiles(root));
    expect(files.map(([role]) => role).sort()).toEqual(["assumed_config", "assumed_names", "baseline", "cosmetic_forms", "engine_data", "mechanics", "reader_names", "team_vocabulary", "volatile_copy"]);
    const copy = mkdtempSync(join(tmpdir(), "areneon-seat-tables-"));
    try {
      const restore = (file: string) => {
        mkdirSync(dirname(join(copy, file)), { recursive: true });
        cpSync(join(root, file), join(copy, file));
      };
      for (const [, file] of files) restore(file);
      const whole = seatTablesSha256(copy);
      expect(whole).toBe(seatTablesSha256(root));
      for (const [role, file] of files) {
        appendFileSync(join(copy, file), " ");
        expect(seatTablesSha256(copy), role).not.toBe(whole);
        restore(file);
      }
      expect(seatTablesSha256(copy)).toBe(whole);
    } finally {
      rmSync(copy, { recursive: true, force: true });
    }
  });
});

describe("the fresh corpus", () => {
  const engine = loadEngine();
  const FORMAT = ACTIVE_FORMAT;
  const dir = `${teamFixtures(FORMAT).datasetDir("fixtures-v1")}/`;
  const dataset = readDataset(dir, loadFixtureInputs(engine, FORMAT, dir));
  const pool = datasetPoolDetail(engine, { format_id: FORMAT, team_dataset: { path: dir, dataset_hash: datasetHash(dataset) }, generation: { excluded_abilities: ["Illusion"] } } as never).pool;
  const options = { engine, vocabulary: goldenTeamVocabulary(), snapshot: loadRulesSnapshot(engine.commit), pool, backend_commit: BACKEND, decisions: 5, max_turns: 100 };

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

describe("the shard's bytes", () => {
  const shard = { schema_version: 1, kind: "damage-aware-games", games: [{ battle: "f0", decisions: [1, 2] }], shard: { index: 0, of: 2 } };

  it("are the canonical form and a newline, as the script wrote them before", () => {
    expect(shardText(shard as never)).toBe(`${jcs(shard as never)}\n`);
  });

  it("fail closed with a rule when the text would pass the engine's string limit", () => {
    const tooBig = { get games(): never { throw new RangeError("Invalid string length"); } };
    expect(() => shardText(tooBig as never)).toThrow(SeatAdmissionError);
    expect(() => shardText(tooBig as never)).toThrow(/shard/);
    expect(() => shardText({ other: 1 } as never)).not.toThrow();
  });

  it("rethrow any other error unchanged", () => {
    const bigint = { games: 10n };
    expect(() => shardText(bigint as never)).toThrow(TypeError);
    expect(() => shardText(bigint as never)).not.toThrow(SeatAdmissionError);
    const other = { get games(): never { throw new RangeError("something else"); } };
    expect(() => shardText(other as never)).toThrow("something else");
  });

  it("refuse a shard whose text is longer than the stated limit, whatever the engine's", () => {
    expect(() => shardText(shard as never, 10)).toThrow(/fewer decisions/);
  });
});
