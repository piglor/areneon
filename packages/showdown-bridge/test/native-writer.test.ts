// The native Episode writer (ADR-032 section 6): bounded concurrent writers, whole files only, and a failed attempt leaves nothing.
import { existsSync, mkdtempSync, readdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { type Json, jcs } from "../src/canonical-json.ts";
import { type Engine, loadEngine, type NativeGameRecord, NativeRecordError, syntheticTeamHashes, teamHash } from "../src/index.ts";
import type { TrainingPool } from "../src/league-generation.ts";
import { NativeAuditError, type NativeWriterFs, writeNativeAttempt } from "../src/native-writer.ts";
import { loadRandomCorpus, playRandomBattle } from "../src/random-corpus.ts";
import { featureSetup } from "../src/league-generation.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";

let engine: Engine;
let pool: TrainingPool;
let records: NativeGameRecord[];
let expected: string[][];
const sides = { p1: "native-wave@test", p2: "random-legal@v1" };
const RUN = "run-native-writer";

beforeAll(async () => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const teams: unknown[][] = [];
  records = [];
  expected = [];
  for (const [i, battle] of loadRandomCorpus().slice(0, 4).entries()) {
    const record = await playRandomBattle(engine, battle);
    teams.push(battle.teams.p1, battle.teams.p2);
    records.push({
      plan_index: i,
      seed: record.seed,
      attempt: 1,
      ledger_hash: "0".repeat(64),
      team_indices: { p1: 2 * i, p2: 2 * i + 1 },
      channels: structuredClone(record.channels),
      team_hashes: { ...record.team_hashes },
      request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) },
      choices: structuredClone(record.choices),
      decisions: [],
      winner: record.winner,
      turns: record.turns,
    });
    (records[i] as NativeGameRecord & { manifest?: unknown }).manifest = record.manifest;
  }
  const sets = teams as unknown as TrainingPool["teams"][number][];
  pool = { teams: sets, hashes: sets.map((s) => teamHash(s)), known_synthetic: syntheticTeamHashes(sets.map((s) => teamHash(s))) };
  for (const [i, record] of records.entries()) {
    const manifest = (record as unknown as { manifest: never }).manifest;
    delete (record as unknown as { manifest?: unknown }).manifest;
    const { nativeSeatEpisodes } = await import("../src/index.ts");
    expected.push((await nativeSeatEpisodes(record, pool, RUN, sides, manifest)).map((e) => jcs(e as unknown as Json)));
    void i;
  }
}, 300_000);

const options = (dir: string, extra: object = {}) => ({ dir, pool, run_id: RUN, manifest: undefined as never, sides: () => sides, concurrency: 2, ...extra });
const withManifest = async (dir: string, extra: object = {}) => {
  const battle = loadRandomCorpus()[0] as ReturnType<typeof loadRandomCorpus>[number];
  const manifest = (await playRandomBattle(engine, battle)).manifest;
  return { ...options(dir, extra), manifest };
};
const scratch = () => join(mkdtempSync(join(tmpdir(), "native-writer-")), "g000001.partial");
const visible = (dir: string) => (existsSync(join(dir, "episodes")) ? readdirSync(join(dir, "episodes")).filter((n) => n.endsWith(".json")) : []);

describe("writeNativeAttempt", () => {
  it("writes each seat's Episode as episodes/<hash>.json, equal to seatEpisodes, and reports the stored refs in game order", async () => {
    const dir = scratch();
    const out = await writeNativeAttempt(records, await withManifest(dir));
    expect(out.games.map((g) => g.plan_index)).toEqual([0, 1, 2, 3]);
    for (const [i, game] of out.games.entries()) {
      expect(game.stored.map((s) => s.behaviour_policy_id)).toEqual([sides.p1, sides.p2]);
      const onDisk = game.stored.map((s) => readFileSync(join(dir, "episodes", `${s.hash}.json`), "utf8").trimEnd());
      expect(onDisk).toEqual(expected[i]);
    }
    expect(readdirSync(join(dir, "episodes")).every((n) => n.endsWith(".json"))).toBe(true);
    expect(out.audit).toEqual({ checked: 0, mismatched: [] });
  }, 120_000);

  it("holds at most `concurrency` records in flight and pulls the next one only when a writer is free (bounded memory)", async () => {
    const dir = scratch();
    let pulled = 0;
    let finished = 0;
    let inFlight = 0;
    let peak = 0;
    async function* source(): AsyncGenerator<NativeGameRecord> {
      for (const record of records) {
        pulled += 1;
        expect(pulled - finished).toBeLessThanOrEqual(2);
        yield record;
      }
    }
    const slow: NativeWriterFs = {
      async write(path, data) {
        inFlight += 1;
        peak = Math.max(peak, inFlight);
        await new Promise((resolve) => setTimeout(resolve, 5));
        writeFileSync(path, data);
        inFlight -= 1;
      },
      rename: renameSync,
    };
    const opts = await withManifest(dir, { fs: slow, onGameDone: () => (finished += 1) });
    await writeNativeAttempt(source(), opts);
    expect(peak).toBeLessThanOrEqual(2 * 2); // two seats per record, two records at once
    expect(finished).toBe(4);
  }, 120_000);

  it("discards the whole attempt when a record is refused partway: nothing is visible, the directory is gone", async () => {
    const dir = scratch();
    const bad = structuredClone(records[2]) as NativeGameRecord;
    bad.team_hashes.p1 = "f".repeat(64);
    await expect(writeNativeAttempt([records[0] as NativeGameRecord, records[1] as NativeGameRecord, bad, records[3] as NativeGameRecord], await withManifest(dir))).rejects.toBeInstanceOf(NativeRecordError);
    expect(existsSync(dir)).toBe(false);
  }, 120_000);

  it("fails the attempt on any tensor-audit mismatch and discards it", async () => {
    const dir = scratch();
    const withDecision = structuredClone(records[0]) as NativeGameRecord;
    const digestOf = (seq: number) => seq.toString(16).padStart(64, "a");
    withDecision.decisions = [...new Set(withDecision.choices.filter((c) => c.player === "p1").map((c) => c.request_seq))].map((request_seq) => ({ player: "p1" as const, request_seq, rows: null, tensor_sha256: digestOf(request_seq) }));
    const wrong = { audit: async () => "2".repeat(64), auditSeat: (side: string) => side === sides.p1 };
    await expect(writeNativeAttempt([withDecision], await withManifest(dir, wrong))).rejects.toBeInstanceOf(NativeAuditError);
    expect(existsSync(dir)).toBe(false);
    const ok = await writeNativeAttempt([withDecision], await withManifest(scratch(), { audit: async (o: { identity: { request_seq: number } }) => digestOf(o.identity.request_seq), auditSeat: (side: string) => side === sides.p1 }));
    expect(ok.audit).toEqual({ checked: withDecision.decisions.length, mismatched: [] });
  }, 120_000);

  it("leaves no partial Episode visible when a write dies midway, and removes the attempt", async () => {
    const dir = scratch();
    let writes = 0;
    const crashing: NativeWriterFs = {
      async write(path, data) {
        writes += 1;
        if (writes === 3) {
          writeFileSync(path, data.slice(0, Math.floor(data.length / 2))); // a torn tmp file, then the process dies
          throw new Error("crash");
        }
        writeFileSync(path, data);
      },
      rename: renameSync,
    };
    const opts = await withManifest(dir, { fs: crashing, keepOnFailure: true });
    await expect(writeNativeAttempt(records, opts)).rejects.toThrow("crash");
    // `keepOnFailure` (a test seam standing for a killed process, which cannot clean up) shows what a crash leaves behind on disk.
    expect(visible(dir).every((n) => !n.startsWith("."))).toBe(true);
    for (const name of visible(dir)) {
      const text = readFileSync(join(dir, "episodes", name), "utf8");
      expect(() => JSON.parse(text)).not.toThrow(); // every visible .json is a whole Episode
    }
    expect(readdirSync(join(dir, "episodes")).some((n) => n.startsWith("."))).toBe(true); // the torn file is only a dot-tmp
    // A new attempt in that directory removes stale tmp files before writing.
    const again = await writeNativeAttempt(records.slice(0, 1), await withManifest(dir));
    expect(again.games).toHaveLength(1);
    expect(readdirSync(join(dir, "episodes")).some((n) => n.startsWith("."))).toBe(false);
  }, 120_000);

  it("asks the rows sidecar for the seats it accepts, and leaves nothing for a decision with no rows", async () => {
    const tiny = JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8")) as { model: { encoder: { options?: unknown } } };
    const withHash = (h: string) => {
      const raw = structuredClone(tiny);
      raw.model.encoder.options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: h } };
      return readTrainingRunConfig(raw);
    };
    let setHash = "";
    try {
      featureSetup(engine, withHash("0".repeat(64)));
    } catch (error) {
      setHash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
    }
    const configs = (featureSetup(engine, withHash(setHash)) as NonNullable<ReturnType<typeof featureSetup>>).configs;
    const dir = scratch();
    const rows = join(dir, "rows");
    const out = await writeNativeAttempt(records.slice(0, 1), await withManifest(dir, { features: { engine, configs, dir: rows }, rowsSeat: (side: string) => side === sides.p1 }));
    expect(out.games).toHaveLength(1);
    expect(existsSync(rows) ? readdirSync(rows) : []).toEqual([]); // no decision carried rows: no sidecar
  }, 120_000);

  it("refuses a concurrency below 1", async () => {
    await expect(writeNativeAttempt(records, await withManifest(scratch(), { concurrency: 0 }))).rejects.toThrow("concurrency");
  });
});
