// The rows sidecar and the tensor audit of a natively played game (ADR-032 sections 5.4 and 6).
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import type { FeatureConfigs } from "../src/candidate-features.ts";
import { episodeHash } from "../src/episode.ts";
import { decisionObservations } from "../src/episode-io.ts";
import { readFeatureRows } from "../src/feature-recompute.ts";
import { type Engine, loadEngine, NativeRecordError, type NativeGameRecord, nativeSeatEpisodes, teamHash, syntheticTeamHashes } from "../src/index.ts";
import { featureSetup, type TrainingPool as GenerationTeamPool } from "../src/league-generation.ts";
import { type AuditExtras, type AuditSheet, auditNativeTensors, differingSheets, nativePlayRows, writeNativeRows } from "../src/native-rows.ts";
import { nodeSha256 } from "../src/player-channel.ts";
import { loadRandomCorpus, playRandomBattle } from "../src/random-corpus.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { episodeFeatureRows } from "../src/training-loader.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";
import { activeFormatSample } from "../src/active-sample.ts";

let engine: Engine;
let configs: FeatureConfigs;
let native: NativeGameRecord;
let pool: GenerationTeamPool;
let episode: Awaited<ReturnType<typeof nativeSeatEpisodes>>[number];
let hash: string;
let rows: Awaited<ReturnType<typeof episodeFeatureRows>>;
let seqs: number[];

const digestOf = (seq: number) => seq.toString(16).padStart(64, "a");

beforeAll(async () => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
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
  configs = (featureSetup(engine, withHash(setHash)) as NonNullable<ReturnType<typeof featureSetup>>).configs;
  const battle = loadRandomCorpus()[0] as ReturnType<typeof loadRandomCorpus>[number];
  const record = await playRandomBattle(engine, battle);
  const sets = [battle.teams.p1, battle.teams.p2] as unknown as GenerationTeamPool["teams"][number][];
  pool = { teams: sets, hashes: sets.map((s) => teamHash(s)), known_synthetic: syntheticTeamHashes(sets.map((s) => teamHash(s))) };
  const base: NativeGameRecord = {
    plan_index: 0,
    seed: record.seed,
    attempt: 0,
    ledger_hash: "0".repeat(64),
    team_indices: { p1: 0, p2: 1 },
    channels: structuredClone(record.channels),
    team_hashes: { ...record.team_hashes },
    request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) },
    choices: structuredClone(record.choices),
    decisions: [],
    winner: record.winner,
    turns: record.turns,
  };
  const sides = { p1: "native-wave@test", p2: "random-legal@v1" };
  [episode] = (await nativeSeatEpisodes(base, pool, "run-rows", sides, record.manifest)) as [typeof episode, ...unknown[]];
  hash = await episodeHash(episode, nodeSha256);
  rows = await episodeFeatureRows(episode, hash, { engine, configs });
  seqs = (await decisionObservations(episode)).map((o) => o.identity.request_seq);
  native = {
    ...base,
    decisions: seqs.map((request_seq, i) => ({ player: "p1" as const, request_seq, rows: JSON.parse(JSON.stringify(rows[i])), tensor_sha256: digestOf(request_seq) })),
  };
}, 300_000);

describe("native play rows", () => {
  it("collects a seat's rows by request number and skips the other seat's", () => {
    const withOther: NativeGameRecord = { ...native, decisions: [...native.decisions, { player: "p2", request_seq: 1, rows: native.decisions[0]?.rows as never, tensor_sha256: digestOf(1) }] };
    const played = nativePlayRows(withOther, "p1");
    expect([...played.keys()]).toEqual(seqs);
    expect(nativePlayRows(withOther, "p2").size).toBe(1);
  });

  it("treats an undefined rows field as no rows", () => {
    const missing = { ...native, decisions: native.decisions.map((d, i) => (i === 0 ? ({ player: d.player, request_seq: d.request_seq, tensor_sha256: d.tensor_sha256 } as never) : d)) };
    expect(nativePlayRows(missing, "p1").has(seqs[0] as number)).toBe(false);
  });

  it("refuses an Episode of the other seat", async () => {
    const dir = join(mkdtempSync(join(tmpdir(), "native-rows-")), "seat");
    await expect(writeNativeRows({ engine, configs }, native, "p2", episode, hash, dir)).rejects.toThrowError(NativeRecordError);
    await expect(auditNativeTensors(native, "p2", episode, async () => "")).rejects.toThrowError(NativeRecordError);
  });

  it("writes nothing when a row names another feature set", async () => {
    const dir = join(mkdtempSync(join(tmpdir(), "native-rows-")), "set");
    const bad: NativeGameRecord = { ...native, decisions: native.decisions.map((d, i) => (i === 0 ? { ...d, rows: { ...(d.rows as object), feature_set_hash: "1".repeat(64) } as never } : d)) };
    expect(await writeNativeRows({ engine, configs }, bad, "p1", episode, hash, dir)).toBe(false);
  }, 60_000);

  it("refuses two decisions of one request", () => {
    const dup: NativeGameRecord = { ...native, decisions: [...native.decisions, native.decisions[0] as never] };
    expect(() => nativePlayRows(dup, "p1")).toThrowError(NativeRecordError);
  });

  it("writes the sidecar the stream writer reads, equal to the recomputation", async () => {
    const dir = mkdtempSync(join(tmpdir(), "native-rows-"));
    expect(await writeNativeRows({ engine, configs }, native, "p1", episode, hash, dir)).toBe(true);
    expect(readFeatureRows(engine, configs, dir)(hash, seqs)).toEqual(JSON.parse(JSON.stringify(rows)));
  }, 60_000);

  it("writes nothing when a decision has no rows", async () => {
    const dir = join(mkdtempSync(join(tmpdir(), "native-rows-")), "gap");
    const gap: NativeGameRecord = { ...native, decisions: native.decisions.map((d, i) => (i === 0 ? { ...d, rows: null } : d)) };
    expect(await writeNativeRows({ engine, configs }, gap, "p1", episode, hash, dir)).toBe(false);
    expect(readFeatureRows(engine, configs, dir)(hash, seqs)).toBeUndefined();
  }, 60_000);
});

describe("native tensor audit", () => {
  it("passes when every decision's digest is the recomputed one", async () => {
    const report = await auditNativeTensors(native, "p1", episode, async (o) => digestOf(o.identity.request_seq));
    expect(report).toEqual({ checked: seqs.length, mismatched: [] });
  });

  it("refuses two decisions of one request", async () => {
    const dup = { ...native, decisions: [...native.decisions, native.decisions[0] as never] };
    await expect(auditNativeTensors(dup, "p1", episode, async (o) => digestOf(o.identity.request_seq))).rejects.toThrowError(NativeRecordError);
  });

  it("refuses a recorded decision the Episode has no observation for", async () => {
    const extra = { ...native, decisions: [...native.decisions, { player: "p1" as const, request_seq: 9999, rows: null, tensor_sha256: digestOf(9999) }] };
    await expect(auditNativeTensors(extra, "p1", episode, async (o) => digestOf(o.identity.request_seq))).rejects.toThrowError(NativeRecordError);
  });

  it("names the decisions whose digest differs or that the record lacks", async () => {
    const changed = { ...native, decisions: native.decisions.slice(1).map((d, i) => (i === 0 ? { ...d, tensor_sha256: "f".repeat(64) } : d)) };
    const report = await auditNativeTensors(changed, "p1", episode, async (o) => digestOf(o.identity.request_seq));
    expect(report.checked).toBe(seqs.length);
    expect(report.mismatched).toEqual(seqs.length > 1 ? [seqs[0], seqs[1]] : [seqs[0]]);
  });
});

describe("the tensor audit of a game played with feature rows", () => {
  it("encodes each decision over the rows its record holds, so a row changed after play is a mismatch", async () => {
    // a digest that reads the rows, as the encoder's does
    const digestWith = async (observation: { identity: { request_seq: number } }, extras?: AuditExtras) =>
      nodeSha256(new TextEncoder().encode(JSON.stringify([observation.identity.request_seq, extras?.candidate_features ?? null])));
    const played = structuredClone(native);
    for (const decision of played.decisions) decision.tensor_sha256 = await digestWith({ identity: decision }, { candidate_features: decision.rows as never });
    const clean = await auditNativeTensors(played, "p1", episode, digestWith);
    expect(clean).toEqual({ checked: seqs.length, mismatched: [] });

    const at = played.decisions.findIndex((d) => ((d.rows as { rows: unknown[] }).rows ?? []).length > 0);
    expect(at).toBeGreaterThanOrEqual(0);
    const changed = structuredClone(played);
    Object.assign((changed.decisions[at]?.rows as { rows: Record<string, unknown>[] }).rows[0] as Record<string, unknown>, { slot: 9 });
    expect((await auditNativeTensors(changed, "p1", episode, digestWith)).mismatched).toEqual([played.decisions[at]?.request_seq]);

    // without rows in the record the query has none: an encoder that needs them then refuses it
    const bare = structuredClone(played);
    for (const decision of bare.decisions) decision.rows = null;
    expect((await auditNativeTensors(bare, "p1", episode, digestWith)).mismatched).toEqual(seqs);
  });
});

describe("the played opponent sheet blocks", () => {
  it("names the decisions whose recomputed block is another, is missing, or has no recorded hash, and refuses more blocks than decisions", async () => {
    const observations = await decisionObservations(episode);
    const blocks = observations.map((_, index) => ({ index }) as unknown as AuditSheet);
    const hashes = await Promise.all(observations.map((_, index) => nodeSha256(new TextEncoder().encode(`{"index":${String(index)}}`))));
    const all = observations.map((o) => o.identity.request_seq);
    const record = { ...native, decisions: all.map((request_seq, index) => ({ player: episode.player, request_seq, rows: null, tensor_sha256: "0".repeat(64), sheet_sha256: hashes[index] as string })) } as NativeGameRecord;
    const last = all.length - 1;
    expect(last).toBeGreaterThan(1);
    expect(await differingSheets(record, episode.player, observations, blocks)).toEqual([]);
    expect(await differingSheets(record, episode.player, observations, [blocks[1] as AuditSheet, ...blocks.slice(1)])).toEqual([all[0]]);
    expect(await differingSheets(record, episode.player, observations, blocks.slice(0, last))).toEqual([all[last]]);
    expect(await differingSheets({ ...record, decisions: record.decisions.slice(1) }, episode.player, observations, blocks)).toEqual([all[0]]);
    await expect(differingSheets(record, episode.player, observations, [...blocks, blocks[0] as AuditSheet])).rejects.toBeInstanceOf(NativeRecordError);
  });
});
