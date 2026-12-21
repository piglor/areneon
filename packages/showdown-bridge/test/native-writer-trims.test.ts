// The native writer's per-Episode cost: an Episode is verified against the hash the writer already holds (no second canonicalisation),
// the training stream takes the bytes the writer produced from memory, and a file's flush runs off the main thread, before its rename.
import { createHash } from "node:crypto";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { type Json, jcs } from "../src/canonical-json.ts";
import { type Engine, EpisodeError, loadEngine, type NativeGameRecord, nativeSeatEpisodes, syntheticTeamHashes, teamHash } from "../src/index.ts";
import type { TrainingPool } from "../src/league-generation.ts";
import { type NativeWriterFs, writeNativeAttempt } from "../src/native-writer.ts";
import { loadRandomCorpus, playRandomBattle } from "../src/random-corpus.ts";
import { type Spooled, writeStoredTrainingStream } from "../src/training-loader.ts";

const seen = vi.hoisted(() => ({ hashes: 0, events: [] as string[], fileSyncs: 0 }));

vi.mock("../src/episode.ts", async (original) => {
  const actual = await original<typeof import("../src/episode.ts")>();
  return { ...actual, episodeHash: (...args: Parameters<typeof actual.episodeHash>) => (seen.hashes++, actual.episodeHash(...args)) };
});
vi.mock("node:fs", async (original) => {
  const actual = await original<typeof import("node:fs")>();
  return {
    ...actual,
    renameSync: (from: string, to: string) => (seen.events.push(`rename:${from}`), actual.renameSync(from, to)),
    fsyncSync: (descriptor: number) => (seen.fileSyncs++, actual.fsyncSync(descriptor)),
  };
});
vi.mock("node:fs/promises", async (original) => {
  const actual = await original<typeof import("node:fs/promises")>();
  return {
    ...actual,
    open: async (path: string, ...rest: unknown[]) => {
      const handle = await (actual.open as (...a: unknown[]) => Promise<import("node:fs/promises").FileHandle>)(path, ...rest);
      const sync = handle.sync.bind(handle);
      handle.sync = async () => {
        await sync();
        seen.events.push(`sync:${path}`);
      };
      return handle;
    },
  };
});

let engine: Engine;
let pool: TrainingPool;
let records: NativeGameRecord[];
let manifest: Awaited<ReturnType<typeof playRandomBattle>>["manifest"];
const sides = { p1: "native-wave@test", p2: "random-legal@v1" };
const RUN = "run-native-writer-trims";

beforeAll(async () => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const teams: unknown[][] = [];
  records = [];
  for (const [i, battle] of loadRandomCorpus().slice(0, 2).entries()) {
    const record = await playRandomBattle(engine, battle);
    manifest = record.manifest;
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
  }
  const sets = teams as unknown as TrainingPool["teams"][number][];
  pool = { teams: sets, hashes: sets.map((s) => teamHash(s)), known_synthetic: syntheticTeamHashes(sets.map((s) => teamHash(s))) };
}, 300_000);

beforeEach(() => {
  seen.hashes = 0;
  seen.events = [];
  seen.fileSyncs = 0;
});

const scratch = () => join(mkdtempSync(join(tmpdir(), "native-writer-trims-")), "g000001.partial");
const options = (dir: string, extra: object = {}) => ({ dir, pool, run_id: RUN, manifest, sides: () => sides, concurrency: 2, ...extra });
const setup = () => ({ known_synthetic: pool.known_synthetic, behaviour_policy_id: sides.p1, routed_behaviour_policy_id: sides.p2 });
const digest = (text: string) => createHash("sha256").update(text).digest("hex");

describe("verifying a persisted Episode", () => {
  it("does not canonicalise and hash the Episode a second time", async () => {
    const dir = scratch();
    const out = await writeNativeAttempt(records, options(dir));
    expect(out.games.flatMap((g) => g.stored)).toHaveLength(4);
    expect(seen.hashes).toBe(0);
  }, 120_000);

  it("keeps the Episode files byte for byte what the canonical text of each Episode is, named by its hash", async () => {
    const dir = scratch();
    const out = await writeNativeAttempt(records, options(dir));
    const want = new Map<string, string>();
    for (const record of records) for (const episode of await nativeSeatEpisodes(record, pool, RUN, sides, manifest)) want.set(digest(jcs(episode as unknown as Json)), `${jcs(episode as unknown as Json)}\n`);
    expect([...want.keys()].sort()).toEqual(out.games.flatMap((g) => g.stored.map((s) => s.hash)).sort());
    expect(readdirSync(join(dir, "episodes")).sort()).toEqual([...want.keys()].map((h) => `${h}.json`).sort());
    for (const [hash, text] of want) expect(readFileSync(join(dir, "episodes", `${hash}.json`), "utf8")).toBe(text);
  }, 120_000);

  it("still refuses bytes that are not the ones the hash names, even when they parse as the same valid Episode (negative control)", async () => {
    const dir = scratch();
    const reformatting: NativeWriterFs = {
      write(path, data) {
        writeFileSync(path, `${JSON.stringify(JSON.parse(data), null, 1)}\n`); // the same Episode, other bytes
        return Promise.resolve();
      },
      rename: (from, to) => writeFileSync(to, readFileSync(from)),
    };
    await expect(writeNativeAttempt(records, options(dir, { fs: reformatting, concurrency: 1 }))).rejects.toBeInstanceOf(EpisodeError);
  }, 120_000);

  it("still refuses a file with a changed byte, and one with its final newline cut off", async () => {
    for (const damage of [(data: string) => data.replace("|switch|", "|Switch|"), (data: string) => data.trimEnd()]) {
      const dir = scratch();
      const damaging: NativeWriterFs = {
        write(path, data) {
          writeFileSync(path, damage(data));
          return Promise.resolve();
        },
        rename: (from, to) => writeFileSync(to, readFileSync(from)),
      };
      await expect(writeNativeAttempt(records, options(dir, { fs: damaging, concurrency: 1 }))).rejects.toBeInstanceOf(EpisodeError);
    }
  }, 120_000);
});

describe("the training stream of a native attempt", () => {
  it("is made from the bytes the writer holds in memory: no spool file and no Episode file is read, and the stream and its hash do not change", async () => {
    const dir = scratch();
    const spool = join(dir, "spool");
    const kept = new Map<string, Spooled>();
    const out = await writeNativeAttempt(records, options(dir, { train: { setup: setup(), spool_dir: spool, seat: () => true, memory: { into: kept, max_chars: Number.MAX_SAFE_INTEGER } } }));
    const stored = out.games.flatMap((g) => g.stored);
    expect([...kept.keys()].sort()).toEqual(stored.map((s) => s.hash).sort());
    const episodes = stored.map(({ hash }) => ({ hash, path: join(dir, "episodes", `${hash}.json`) }));
    const fromDisk = join(dir, "disk.jsonl");
    const diskSet = await writeStoredTrainingStream({ episodes, evaluation_manifests: [], ...setup(), spool }, { path: fromDisk });
    rmSync(spool, { recursive: true });
    rmSync(join(dir, "episodes"), { recursive: true });
    const fromMemory = join(dir, "memory.jsonl");
    const memorySet = await writeStoredTrainingStream({ episodes, evaluation_manifests: [], ...setup(), spool, spooled: kept }, { path: fromMemory });
    expect(readFileSync(fromMemory, "utf8")).toBe(readFileSync(fromDisk, "utf8"));
    expect(memorySet).toEqual(diskSet);
    expect(memorySet.stream_sha256).toBe(digest(readFileSync(fromMemory, "utf8")));
  }, 120_000);

  it("keeps no more in memory than its bound, and the rest is read from the spool as before", async () => {
    const dir = scratch();
    const spool = join(dir, "spool");
    const kept = new Map<string, Spooled>();
    const out = await writeNativeAttempt(records, options(dir, { train: { setup: setup(), spool_dir: spool, seat: () => true, memory: { into: kept, max_chars: 0 } } }));
    expect(kept.size).toBe(0);
    const stored = out.games.flatMap((g) => g.stored);
    expect(readdirSync(spool)).toHaveLength(stored.length);
    const episodes = stored.map(({ hash }) => ({ hash, path: join(dir, "episodes", `${hash}.json`) }));
    const set = await writeStoredTrainingStream({ episodes, evaluation_manifests: [], ...setup(), spool, spooled: kept }, { path: join(dir, "s.jsonl") });
    expect(set.examples).toBeGreaterThan(0);
  }, 120_000);
});

describe("the flush of an Episode file", () => {
  it("runs off the main thread and finishes before the file is renamed into place; only the directory is flushed synchronously", async () => {
    const dir = scratch();
    const out = await writeNativeAttempt(records, options(dir));
    const tmps = out.games.flatMap((g) => g.stored).map((s) => join(dir, "episodes", `.${s.hash}.tmp`));
    expect(tmps).toHaveLength(4);
    for (const tmp of tmps) {
      const sync = seen.events.indexOf(`sync:${tmp}`);
      const rename = seen.events.indexOf(`rename:${tmp}`);
      expect(sync).toBeGreaterThanOrEqual(0);
      expect(rename).toBeGreaterThan(sync);
    }
    expect(seen.fileSyncs).toBe(1); // the episodes directory, after the last rename
  }, 120_000);
});
