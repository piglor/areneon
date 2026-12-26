// The native Episode writer (ADR-032 section 6): bounded concurrent writers, whole files only, and a failed attempt leaves nothing.
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { episodeHash } from "../src/episode.ts";
import { decisionObservations } from "../src/episode-io.ts";
import { nodeSha256 } from "../src/player-channel.ts";
import { episodeFeatureRows, writeStoredTrainingStream } from "../src/training-loader.ts";
import type { FeatureConfigs } from "../src/candidate-features.ts";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { type Json, jcs } from "../src/canonical-json.ts";
import { type Engine, EpisodeError, loadEngine, type NativeGameRecord, NativeRecordError, syntheticTeamHashes, teamHash } from "../src/index.ts";
import type { TrainingPool } from "../src/league-generation.ts";
import { NativeAuditError, type NativeWriterFs, writeNativeAttempt } from "../src/native-writer.ts";
import { loadRandomCorpus, playRandomBattle } from "../src/random-corpus.ts";
import { featureSetup } from "../src/league-generation.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";
import { activeFormatSample } from "../src/active-sample.ts";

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
    const first = withDecision.decisions[0]?.request_seq as number;
    const failed = await writeNativeAttempt([withDecision], await withManifest(dir, wrong)).catch((e: unknown) => e);
    expect(failed).toBeInstanceOf(NativeAuditError);
    // It names the comparison, the game, the seat and the decisions, and no hash of what was compared.
    expect((failed as NativeAuditError).seen).toEqual({ comparison: "tensor_digest", plan_index: withDecision.plan_index, player: "p1", request_seqs: withDecision.decisions.map((d) => d.request_seq) });
    expect((failed as Error).message).toContain(`tensor digest of game ${String(withDecision.plan_index)}, p1, request ${String(first)} and ${String(withDecision.decisions.length - 1)} more`);
    expect((failed as Error).message).not.toMatch(/[0-9a-f]{16}/);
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
    const opts = await withManifest(dir, { fs: { ...crashing, keepOnFailure: true } });
    await expect(writeNativeAttempt(records, opts)).rejects.toThrow("crash");
    // `fs.keepOnFailure` (a test seam standing for a killed process, which cannot clean up) shows what a crash leaves behind on disk.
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
    const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { model: { encoder: { options?: unknown } } };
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

  it("fsyncs the episodes directory after every rename, so a finished rename survives a crash", async () => {
    const dir = scratch();
    const events: string[] = [];
    const spy: NativeWriterFs = {
      write: async (path, data) => writeFileSync(path, data),
      rename: (from, to) => {
        events.push("rename");
        renameSync(from, to);
      },
      syncDir: (path) => events.push(`sync:${path}`),
    };
    await writeNativeAttempt(records.slice(0, 2), await withManifest(dir, { fs: spy }));
    expect(events.filter((e) => e === "rename")).toHaveLength(4);
    const last = events.lastIndexOf("rename");
    expect(events.slice(last + 1)).toContain(`sync:${join(dir, "episodes")}`);
  }, 120_000);

  it("does not offer keepOnFailure on the public options", async () => {
    // @ts-expect-error keepOnFailure is a seam of the file operations, not of the options
    const bad: Parameters<typeof writeNativeAttempt>[1] = { ...(await withManifest(scratch())), keepOnFailure: true };
    expect(bad).toBeDefined();
  });

  it("discards the attempt and rethrows when onGameDone throws, with every writer drained", async () => {
    const dir = scratch();
    let calls = 0;
    const opts = await withManifest(dir, {
      onGameDone: () => {
        calls += 1;
        throw new Error("done hook");
      },
    });
    await expect(writeNativeAttempt(records, opts)).rejects.toThrow("done hook");
    expect(calls).toBeGreaterThanOrEqual(1);
    expect(existsSync(dir)).toBe(false);
  }, 120_000);

  it("discards the attempt when the record iterator throws", async () => {
    const dir = scratch();
    async function* broken(): AsyncGenerator<NativeGameRecord> {
      yield records[0] as NativeGameRecord;
      throw new Error("iterator broke");
    }
    await expect(writeNativeAttempt(broken(), await withManifest(dir))).rejects.toThrow("iterator broke");
    expect(existsSync(dir)).toBe(false);
  }, 120_000);

  it("writes a non-empty rows sidecar, and removes the rows directory when the attempt fails", async () => {
    const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { model: { encoder: { options?: unknown } } };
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
    const configs: FeatureConfigs = (featureSetup(engine, withHash(setHash)) as NonNullable<ReturnType<typeof featureSetup>>).configs;
    const probe = await withManifest(scratch());
    const base = structuredClone(records[0]) as NativeGameRecord;
    const { nativeSeatEpisodes } = await import("../src/index.ts");
    const [episode] = (await nativeSeatEpisodes(base, pool, RUN, sides, probe.manifest)) as [Awaited<ReturnType<typeof nativeSeatEpisodes>>[number]];
    const hash = await episodeHash(episode, nodeSha256);
    const rows = await episodeFeatureRows(episode, hash, { engine, configs });
    const seqs = (await decisionObservations(episode)).map((o) => o.identity.request_seq);
    const withRows: NativeGameRecord = { ...base, decisions: seqs.map((request_seq, i) => ({ player: "p1" as const, request_seq, rows: JSON.parse(JSON.stringify(rows[i])), tensor_sha256: "a".repeat(64) })) };
    const dir = scratch();
    const rowsDir = join(dir, "rows");
    const extra = { features: { engine, configs, dir: rowsDir }, rowsSeat: (side: string) => side === sides.p1 };
    await writeNativeAttempt([withRows], await withManifest(dir, extra));
    expect(readdirSync(rowsDir)).toEqual([`${hash}.rows.json`]);
    const failing = scratch();
    const failingRows = join(failing, "rows");
    const bad = structuredClone(records[1]) as NativeGameRecord;
    bad.team_hashes.p1 = "f".repeat(64);
    await expect(writeNativeAttempt([withRows, bad], await withManifest(failing, { ...extra, features: { engine, configs, dir: failingRows }, concurrency: 1 }))).rejects.toBeInstanceOf(NativeRecordError);
    expect(existsSync(failingRows)).toBe(false);
    expect(existsSync(failing)).toBe(false);
  }, 240_000);

  it("refuses a concurrency below 1", async () => {
    await expect(writeNativeAttempt(records, await withManifest(scratch(), { concurrency: 0 }))).rejects.toThrow("concurrency");
  });
});

// The bytes of a whole small native attempt, pinned: the Episode files (sorted by name) and the training stream the stored feed makes of them.
// These digests were taken before the writer and stream optimisations of #1686 and must not move with them.
describe("the bytes of a native attempt are pinned (#1686)", () => {
  const digest = (parts: string[]): string => createHash("sha256").update(parts.join("\n")).digest("hex");
  it("the Episode files and the training stream keep their bytes", async () => {
    const dir = scratch();
    const out = await writeNativeAttempt(records, await withManifest(dir));
    const names = readdirSync(join(dir, "episodes")).filter((n) => n.endsWith(".json")).sort();
    const files = names.map((n) => readFileSync(join(dir, "episodes", n), "utf8"));
    const stream = join(dir, "stream.jsonl");
    const set = await writeStoredTrainingStream(
      { episodes: out.games.flatMap((g) => g.stored).map(({ hash }) => ({ hash, path: join(dir, "episodes", `${hash}.json`) })), evaluation_manifests: [], known_synthetic: pool.known_synthetic, behaviour_policy_id: sides.p1, routed_behaviour_policy_id: sides.p2 },
      { path: stream },
    );
    expect({ episodes: names.length, files: digest(files), stream: digest([readFileSync(stream, "utf8")]), examples: set.examples, set: set.stream_sha256 }).toEqual(PINNED);
  }, 120_000);
});
const PINNED = { episodes: 8, files: "7b7f42c95a83a23bf6448fe6647b6e177bc9df9743ddcbcb25d756ea85b7e5a4", stream: "23b4917afd045740b44d9283620d554f41b4a8c94fd987ba0aa198cc7d047ab4", examples: 133, set: "23b4917afd045740b44d9283620d554f41b4a8c94fd987ba0aa198cc7d047ab4" };

// The Episode is verified once, from its persisted bytes, before anything is derived from it (rows, audit, the spooled training examples).
describe("the writer checks the persisted Episode before it derives anything", () => {
  const setup = () => ({ known_synthetic: pool.known_synthetic, behaviour_policy_id: sides.p1, routed_behaviour_policy_id: sides.p2 });

  it("refuses an Episode whose persisted bytes carry an opponent's hidden line, with no row, audit or spool output made", async () => {
    const dir = scratch();
    const spool = join(dir, "spool");
    let audited = 0;
    const planting: NativeWriterFs = {
      write(path, data) {
        const episode = JSON.parse(data) as { channel: string[] };
        episode.channel = [...episode.channel.slice(0, 30), "|split|p2", ...episode.channel.slice(30)];
        writeFileSync(path, `${jcs(episode as unknown as Json)}\n`);
        return Promise.resolve();
      },
      rename: renameSync,
    };
    const opts = await withManifest(dir, {
      fs: planting,
      concurrency: 1,
      train: { setup: setup(), spool_dir: spool, seat: () => true },
      audit: () => (audited++, Promise.resolve("a".repeat(64))),
      auditSeat: () => true,
      features: { engine, configs: {} as FeatureConfigs, dir: join(dir, "rows") },
      rowsSeat: () => true,
    });
    await expect(writeNativeAttempt(records, opts)).rejects.toBeInstanceOf(EpisodeError);
    expect(audited).toBe(0);
    expect(existsSync(join(dir, "rows"))).toBe(false);
    expect(existsSync(spool) ? readdirSync(spool) : []).toEqual([]);
  }, 120_000);

  it("refuses a file that is not the Episode its name addresses (one changed byte after the write)", async () => {
    const dir = scratch();
    const spool = join(dir, "spool");
    const changing: NativeWriterFs = {
      write(path, data) {
        writeFileSync(path, data.replace("|switch|", "|Switch|"));
        return Promise.resolve();
      },
      rename: renameSync,
    };
    const opts = await withManifest(dir, { fs: changing, concurrency: 1, train: { setup: setup(), spool_dir: spool, seat: () => true } });
    await expect(writeNativeAttempt(records, opts)).rejects.toBeInstanceOf(EpisodeError);
    expect(existsSync(spool) ? readdirSync(spool) : []).toEqual([]);
  }, 120_000);

  it("spools each trained seat's examples, and the stream made from the spool alone is the pinned stream (no Episode file is read)", async () => {
    const dir = scratch();
    const spool = join(dir, "spool");
    const out = await writeNativeAttempt(records, await withManifest(dir, { train: { setup: setup(), spool_dir: spool, seat: () => true } }));
    const stored = out.games.flatMap((g) => g.stored);
    expect(readdirSync(spool).length).toBe(stored.length);
    const episodes = stored.map(({ hash }) => ({ hash, path: join(dir, "episodes", `${hash}.json`) }));
    // The spool holds what the stream holds: the stream is made without opening any Episode file.
    rmSync(join(dir, "episodes"), { recursive: true });
    const stream = join(dir, "stream.jsonl");
    const set = await writeStoredTrainingStream({ episodes, evaluation_manifests: [], ...setup(), spool }, { path: stream });
    const bytes = readFileSync(stream, "utf8");
    expect({ stream: createHash("sha256").update(bytes).digest("hex"), examples: set.examples, set: set.stream_sha256 }).toEqual({ stream: PINNED.stream, examples: PINNED.examples, set: PINNED.set });
  }, 120_000);
});
