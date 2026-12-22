import { existsSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { zstdDecompressSync } from "node:zlib";
import { MAX_OBJECT_BYTES, type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { readRunArchiveIndex, type RunArchiveIndex } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { deleteProbeKey, indexKey, newestGeneration, openRun, packGeneration, partKey, resultsPrefix, RUN_ARCHIVE_REFUSALS, RunArchiveError, type RunArchiveRefusal, runArchiveLayout, SEGMENT_BYTES, sha256Of } from "../src/run-archive.ts";
import { pushCommitted, pushGeneration, pushStateFile, readPushState, storedIndex } from "../src/run-archive-push.ts";
import { commit, event, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, tinyConfig } from "./run-archive-support.ts";

const SEGMENT = 1000;
const small = { segmentBytes: SEGMENT };
let root: string;
beforeEach(() => void (root = scratchDir()));
afterEach(() => removeDir(root));

const refusal = async (action: () => unknown): Promise<RunArchiveRefusal | string> => {
  try {
    await action();
  } catch (error) {
    if (error instanceof RunArchiveError) return error.code;
    throw error;
  }
  return "none";
};
const indexOf = async (store: ObjectStore, generation: number): Promise<RunArchiveIndex> => (await storedIndex(store, RUN_KEY, generation)) as RunArchiveIndex;
/** The archived files of a generation, unpacked from the bucket. */
async function unpacked(store: ObjectStore, generation: number): Promise<Map<string, Buffer>> {
  const index = await indexOf(store, generation);
  const pieces = await Promise.all(index.parts.map(async (part) => zstdDecompressSync((await store.get(partKey(RUN_KEY, part.sha256))) as Uint8Array)));
  const bytes = Buffer.concat(pieces);
  let at = 0;
  return new Map(index.files.map((file) => [file.path, bytes.subarray(at, (at += file.size))]));
}

describe("the archive of one generation", () => {
  it("holds every file of the generation, its checkpoints and its run files, byte for byte, in bounded parts", async () => {
    const dir = makeRun(root, 2);
    put(dir, "native/g000001.json", "{}");
    const store = newStore();
    expect(await pushCommitted(store, await openRun(dir), small)).toBe(1);
    const index = await indexOf(store, 1);
    expect(index.parts.length).toBeGreaterThan(3);
    expect(index.parts.slice(0, -1).every((part) => part.raw_size === SEGMENT)).toBe(true);
    const files = await unpacked(store, 1);
    expect([...files.keys()].filter((path) => !path.startsWith("checkpoints/"))).toEqual([
      "generations/g000001/empty.txt",
      "generations/g000001/episodes/a.json",
      "generations/g000001/manifest.json",
      "generations/g000001/stream.jsonl",
      "metrics/g000001.json",
      "native/g000001.json",
      "run-config.json",
    ]);
    expect(files.size).toBe(9);
    for (const [path, bytes] of files) expect(bytes.equals(readFileSync(join(dir, path))), path).toBe(true);
    expect(index.files.map((file) => file.sha256)).toEqual([...files.values()].map(sha256Of));
  });

  it("is the same objects each time, and its parts fit the store whatever they hold", async () => {
    const run = await openRun(makeRun(root, 1));
    const [a, b] = [newStore(), newStore()];
    await pushGeneration(a, run, 0, null, SEGMENT);
    await pushGeneration(b, run, 0, null, SEGMENT);
    expect(a.keys()).toEqual(b.keys());
    expect(SEGMENT_BYTES * 1.01).toBeLessThan(MAX_OBJECT_BYTES);
  });

  it("names the index before it, and generation 0 names none", async () => {
    const run = await openRun(makeRun(root, 2));
    const store = newStore();
    await pushCommitted(store, run, small);
    expect((await indexOf(store, 0)).previous_index_hash).toBeUndefined();
    expect((await indexOf(store, 1)).previous_index_hash).toBe(sha256Of((await store.get(indexKey(RUN_KEY, 0))) as Uint8Array));
    const state = readPushState(run);
    expect(state?.confirmed_generation).toBe(1);
    for (const [g, confirmed] of state?.generations.entries() ?? []) {
      expect(confirmed.index_hash).toBe(sha256Of((await store.get(indexKey(RUN_KEY, g))) as Uint8Array));
      expect(confirmed.manifest_sha256).toBe(sha256Of(readFileSync(join(run.dir, `generations/g00000${g}/manifest.json`))));
    }
  });
});

describe("the changing files of a run", () => {
  it("are archived together as they stand, but for a line that is still being written", async () => {
    const dir = makeRun(root, 2);
    writeFileSync(join(dir, "backend-events.jsonl"), `${event(0)}${event(2)}{"torn`);
    put(dir, "native/own-model-check.json", "{}");
    const store = newStore();
    await pushCommitted(store, await openRun(dir), small);
    for (const generation of [0, 1]) {
      const files = await unpacked(store, generation);
      expect(files.get("backend-events.jsonl")?.toString()).toBe(event(0) + event(2));
      expect(files.has("native/own-model-check.json")).toBe(true);
    }
  });

  it("are read until two readings agree, and never while the loop is changing them", async () => {
    const dir = makeRun(root, 1);
    writeFileSync(join(dir, "backend-events.jsonl"), event(0));
    let reads = 0;
    const at = (text: string): Map<string, Buffer> => new Map([["backend-events.jsonl", Buffer.from(text)]]);
    const answers = [at("a"), null, at("b"), at("c"), at("c")];
    const found = await growingFiles(dir, () => answers[reads++] as Map<string, Buffer> | null, () => Promise.resolve());
    expect([...found.values()].map(String)).toEqual(["c"]);
    expect(reads).toBe(5);
    put(dir, "native/.own-model-check-next.json", "{}");
    expect(await refusal(() => growingFiles(dir, undefined, () => Promise.resolve()))).toBe("run_busy");
    rmSync(join(dir, "native/.own-model-check-next.json"));
    expect((await growingFiles(dir)).get("backend-events.jsonl")?.toString()).toBe(event(0));
  });

  it("does not stop a second look at an archive when it has grown since", async () => {
    const dir = makeRun(root, 1);
    writeFileSync(join(dir, "backend-events.jsonl"), event(0));
    const run = await openRun(dir);
    const store = newStore();
    await pushCommitted(store, run, small);
    writeFileSync(join(dir, "backend-events.jsonl"), event(0) + event(1));
    rmSync(`${dir}.push`, { recursive: true });
    expect(await pushCommitted(store, run, small)).toBe(0);
  });
});

describe("pushing as the run commits", () => {
  it("puts only what is not confirmed yet, and waits for the metrics of the newest generation", async () => {
    const dir = makeRun(root, 1);
    const run = await openRun(dir);
    const store = newStore();
    const said: string[] = [];
    expect(await pushCommitted(store, run, { ...small, say: (line) => said.push(line) })).toBe(0);
    const before = store.writes.length;
    commit(dir, 1, { metrics: false });
    expect(await pushCommitted(store, run, small)).toBe(0);
    expect(store.writes).toHaveLength(before);
    commit(dir, 2);
    expect(await pushCommitted(store, run, small)).toBe(2); // generation 1's metrics were lost: it goes without them
    expect((await indexOf(store, 1)).files.some((file) => file.path.startsWith("metrics/"))).toBe(false);
    expect(said).toEqual(["generation 0 is in the bucket"]);
  });

  it("has nothing to do before the first commit", async () => {
    const dir = makeRun(root, 0);
    expect(newestGeneration(dir)).toBeNull();
    expect(await pushCommitted(newStore(), await openRun(dir), small)).toBeNull();
    commit(dir, 0);
    rmSync(join(dir, "generations/g000000"), { recursive: true });
    expect(newestGeneration(dir)).toBeNull();
  });

  it("goes on after a crash at any write, leaving parts nothing names but one whole archive", async () => {
    const run = await openRun(makeRun(root, 1));
    const whole = newStore();
    await pushCommitted(whole, run, small);
    for (let writes = 0; writes < whole.writes.length; writes += 1) {
      rmSync(`${run.dir}.push`, { recursive: true, force: true });
      const store = newStore();
      let left = writes;
      const failing = Object.assign(Object.create(store) as ObjectStore, {
        putIfAbsent: (key: string, body: Uint8Array) => (left-- > 0 ? store.putIfAbsent(key, body) : Promise.reject(new ObjectStoreError("unavailable"))),
        get: (key: string) => store.get(key),
      });
      await expect(pushCommitted(failing, run, small)).rejects.toThrow("could not be reached");
      expect(existsSync(pushStateFile(run.dir))).toBe(false);
      expect(await pushCommitted(store, run, small)).toBe(0);
      expect(store.keys()).toEqual(whole.keys());
    }
  });

  it("accepts an archive another compressor version wrote, and refuses one of other files", async () => {
    const run = await openRun(makeRun(root, 1));
    const written = newStore();
    await pushCommitted(written, run, small);
    const index = await indexOf(written, 0);
    const again = async (change: (copy: RunArchiveIndex) => void): Promise<string> => {
      const copy = structuredClone(index);
      change(copy);
      const store = newStore();
      const { jcs } = await import("@areneon/showdown-bridge");
      store.seed(indexKey(RUN_KEY, 0), new TextEncoder().encode(jcs(readRunArchiveIndex(copy) as never)));
      rmSync(`${run.dir}.push`, { recursive: true, force: true });
      const code = await refusal(() => pushCommitted(store, run, small));
      expect(store.writes).toEqual([]);
      return code;
    };
    expect(await again((copy) => ((copy.codec.library = "9.9.9"), (copy.parts[0].sha256 = "e".repeat(64))))).toBe("none");
    expect(await again((copy) => (copy.files[0].sha256 = "e".repeat(64)))).toBe("index_mismatch");
  });

  it("refuses a part that is not stored as its name says", async () => {
    const run = await openRun(makeRun(root, 1));
    const good = newStore();
    await pushCommitted(good, run, small);
    rmSync(`${run.dir}.push`, { recursive: true });
    const store = newStore();
    store.seed(good.writes[0] as string, new Uint8Array([1]));
    expect(await refusal(() => pushCommitted(store, run, small))).toBe("part_mismatch");
  });

  it("refuses a stored index that is not one, not canonical or of another generation", async () => {
    const run = await openRun(makeRun(root, 2));
    const good = newStore();
    await pushCommitted(good, run, small);
    const first = (await good.get(indexKey(RUN_KEY, 0))) as Uint8Array;
    for (const bytes of [new Uint8Array([0xff]), Buffer.from("{}"), Buffer.from(`${Buffer.from(first).toString()}\n`), (await good.get(indexKey(RUN_KEY, 1))) as Uint8Array]) {
      const store = newStore();
      store.seed(indexKey(RUN_KEY, 0), bytes);
      expect(await refusal(() => pushGeneration(store, run, 0, null, SEGMENT))).toBe("index_invalid");
    }
  });

  it("takes nothing for confirmed once an index is gone from the bucket or is another one", async () => {
    const run = await openRun(makeRun(root, 3));
    const good = newStore();
    await pushCommitted(good, run, small);
    const state = readFileSync(pushStateFile(run.dir));
    for (const [bytes, recheck, code] of [
      [null, false, "confirmed_lost"],
      [new Uint8Array([1]), true, "confirmed_lost"],
      [new Uint8Array([1]), false, "none"], // between two rounds only their presence is looked at
    ] as const) {
      writeFileSync(pushStateFile(run.dir), state);
      const store = newStore();
      for (const key of good.keys()) store.seed(key, (await good.get(key)) as Uint8Array);
      const without = Object.assign(Object.create(store) as typeof store, { list: async (prefix: string) => (await store.list(prefix)).filter((key) => key !== indexKey(RUN_KEY, 1)), get: (key: string) => store.get(key) });
      if (bytes !== null) store.seed(indexKey(RUN_KEY, 1), bytes);
      expect(await refusal(() => pushCommitted(bytes === null ? without : store, run, { ...small, recheck }))).toBe(code);
      expect(existsSync(pushStateFile(run.dir))).toBe(code === "none");
    }
  });

  it("refuses the push state of another run", async () => {
    const run = await openRun(makeRun(root, 1));
    await pushCommitted(newStore(), run, small);
    expect(await refusal(() => readPushState({ ...run, runKey: "another" }))).toBe("index_mismatch");
    const state = readPushState(run);
    writeFileSync(pushStateFile(run.dir), JSON.stringify({ ...state, confirmed_generation: 7 }));
    expect(await refusal(() => readPushState(run))).toBe("index_mismatch");
  });
});

describe("what is never archived", () => {
  it.each([
    ["a private lineage", { lineage_id: "private-main" }, "run_private"],
    ["a private pool", { private_pool: { share_permille: 150 } }, "run_private"],
    ["a config that is not one", { seeds: null }, "run_invalid"],
  ])("%s", async (_, change, code) => {
    const dir = makeRun(root, 1);
    put(dir, "run-config.json", JSON.stringify({ ...tinyConfig(), ...change }));
    expect(await refusal(() => openRun(dir))).toBe(code);
  });

  it("a population run, or a directory without a run", async () => {
    const dir = makeRun(root, 1);
    expect(await refusal(() => openRun(root))).toBe("run_invalid");
    const { readdirSync } = await import("node:fs");
    const samples = new URL("../../../fixtures/contracts/v1/training-run-config/valid/", import.meta.url);
    const population = readdirSync(samples).map((name) => readFileSync(new URL(name, samples), "utf8")).find((text) => "population" in (JSON.parse(text) as object));
    put(dir, "run-config.json", population as string);
    expect(await refusal(() => openRun(dir))).toBe("run_unsupported");
  });

  it.each([
    ["a changed file", (dir: string) => put(dir, "generations/g000000/episodes/a.json", "{}"), "generation_changed"],
    ["a file its manifest does not list", (dir: string) => put(dir, "generations/g000000/more.json", "{}"), "generation_changed"],
    ["a missing file", (dir: string) => rmSync(join(dir, "generations/g000000/empty.txt")), "generation_changed"],
    ["a link", (dir: string) => symlinkSync("/etc/hostname", join(dir, "generations/g000000/link")), "generation_invalid"],
    ["a missing checkpoint", (dir: string) => rmSync(join(dir, "checkpoints"), { recursive: true }), "generation_invalid"],
    ["a missing manifest", (dir: string) => rmSync(join(dir, "generations/g000000/manifest.json")), "generation_invalid"],
    ["a gap", (dir: string) => put(dir, "generations/g000002/manifest.json", "{}"), "generation_gap"],
  ])("a generation with %s", async (_, change, code) => {
    const dir = makeRun(root, 1);
    const store = newStore();
    const run = await openRun(dir);
    change(dir);
    expect(await refusal(() => pushCommitted(store, run, small))).toBe(code);
    expect(store.keys().some((key) => key.includes("/generations/"))).toBe(false);
  });

  it("a run with a file the archive has no place for, while every file it knows is kept", async () => {
    const dir = makeRun(root, 1);
    const kept = ["native/host.json", "native/profile.json", "native/sheet-config.json", "native/a-later-record.json", "warm-start/records/battle.json", "warm-start/records/preview.json"];
    for (const path of kept) put(dir, path, "{}");
    put(dir, "native/.summary-g000001.json", "{}"); // being written: not kept, not refused
    const run = await openRun(dir);
    const store = newStore();
    await pushCommitted(store, run, small);
    expect((await indexOf(store, 0)).files.map((file) => file.path)).toEqual(expect.arrayContaining(kept));
    for (const path of ["teacher/x/stream.jsonl", "native/other.txt", "native/x/y.json", "notes.txt"]) {
      put(dir, path, "x");
      expect(await refusal(() => packGeneration(run, 0, null)), path).toBe("run_file_unknown");
      rmSync(join(dir, path));
    }
  });

  it("a generation of another config, or a checkpoint that is not what its name says", async () => {
    const dir = makeRun(root, 1);
    const run = await openRun(dir);
    expect(await refusal(() => packGeneration({ ...run, configHash: "0".repeat(64) }, 0, null))).toBe("generation_changed");
    const { checkpoints } = JSON.parse(readFileSync(join(dir, "generations/g000000/manifest.json"), "utf8")) as { checkpoints: { battle: string } };
    put(dir, `checkpoints/${checkpoints.battle}.safetensors`, "other");
    expect(await refusal(() => packGeneration(run, 0, null))).toBe("generation_changed");
  });
});

describe("the keys", () => {
  it("admits parts and indexes of this run only, and never the key the delete check asks for", () => {
    const layout = runArchiveLayout(RUN_KEY);
    expect(layout.allowsKey(partKey(RUN_KEY, "a".repeat(64)))).toBe(true);
    expect(layout.allowsKey(indexKey(RUN_KEY, 3))).toBe(true);
    for (const key of [deleteProbeKey(RUN_KEY), partKey("other", "a".repeat(64)), partKey(RUN_KEY, "a"), `${resultsPrefix(RUN_KEY)}generations/x.json`]) expect(layout.allowsKey(key), key).toBe(false);
    expect(layout.allowsListPrefix(resultsPrefix(RUN_KEY))).toBe(false);
    expect(layout.overwriteKey).toBeNull();
    expect(() => resultsPrefix("../x")).toThrow("run key");
  });

  it("has one fixed message for every refusal", () => {
    expect(new Set(RUN_ARCHIVE_REFUSALS.map((code) => new RunArchiveError(code).message)).size).toBe(RUN_ARCHIVE_REFUSALS.length);
  });
});
