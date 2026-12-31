import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { zstdDecompressSync } from "node:zlib";
import { MAX_OBJECT_BYTES, type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { readRunArchiveIndex, type RunArchiveIndex } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { deleteProbeKey, indexKey, newestGeneration, openRun, partKey, resultsPrefix, RUN_ARCHIVE_REFUSALS, RunArchiveError, type RunArchiveRefusal, runArchiveLayout, SEGMENT_BYTES, sha256Of } from "../src/run-archive.ts";
import { packGeneration } from "../src/run-archive-pack.ts";
import { growingFiles, keepRecords, keptRecords, MAX_RECORD_BYTES } from "../src/run-archive-records.ts";
import { lockPush, pushCommitted, pushGeneration, pushStateFile, readPushState, storedIndex } from "../src/run-archive-push.ts";
import { commit, event, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, tinyConfig } from "./run-archive-support.ts";

const SEGMENT = 1000;
const small = { segmentBytes: SEGMENT };
const FIRST = { previous: null, watch: null };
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

const code = (action: () => unknown): string => {
  try {
    action();
  } catch (error) {
    return (error as RunArchiveError).code;
  }
  return "none";
};

describe("the archive of one generation", () => {
  it("does not take a copy of networks made for a measurement: it holds no run config", async () => {
    const dir = makeRun(root, 2);
    expect((await openRun(dir)).dir).toBe(dir);
    // what scripts/two_units.py leaves out of its copies, and the marker it adds
    rmSync(join(dir, "run-config.json"));
    put(dir, "ONLY-FOR-THIS-MEASUREMENT.json", "{}");
    expect(await refusal(() => openRun(dir))).toBe("run_invalid");
  });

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
      "generations/g000001/episodes/a.json",
      "generations/g000001/learner-path.json",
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
    await pushGeneration(a, run, 0, FIRST, SEGMENT);
    await pushGeneration(b, run, 0, FIRST, SEGMENT);
    expect(a.keys()).toEqual(b.keys());
    expect(SEGMENT_BYTES * 1.01).toBeLessThan(MAX_OBJECT_BYTES);
  });

  it("names the index before it, and generation 0 names none", async () => {
    const run = await openRun(makeRun(root, 2));
    const store = newStore();
    await pushCommitted(store, run, small);
    expect((await indexOf(store, 0)).previous_index_hash).toBeUndefined();
    expect((await indexOf(store, 1)).newest_watch_sequence).toBeUndefined();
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
  const LOG = "backend-events.jsonl";

  it("are archived as they were while the generation was the newest, but for a line that is still being written", async () => {
    const dir = makeRun(root, 1);
    const run = await openRun(dir);
    const store = newStore();
    writeFileSync(join(dir, LOG), `${event(0)}${event(1)}{"torn`);
    put(dir, "native/own-model-check.json", '"at 0"');
    await keepRecords(dir); // as every look at the run does
    commit(dir, 1);
    put(dir, "native/own-model-check.json", '"at 1"');
    writeFileSync(join(dir, LOG), event(0) + event(1) + event(2));
    await pushCommitted(store, run, small);
    const [first, second] = [await unpacked(store, 0), await unpacked(store, 1)];
    expect([first.get(LOG)?.toString(), first.get("native/own-model-check.json")?.toString()]).toEqual([event(0) + event(1), '"at 0"']);
    expect([second.get(LOG)?.toString(), second.get("native/own-model-check.json")?.toString()]).toEqual([event(0) + event(1) + event(2), '"at 1"']);
    expect((await indexOf(store, 0)).run_records_kept).toBe(true);
    expect(keptRecords(dir, 0)).toBeNull(); // in the bucket: the copies are gone
  });

  it("are not stored with a generation whose time was missed: a later copy could be ahead of the archive", async () => {
    const dir = makeRun(root, 3);
    writeFileSync(join(dir, LOG), event(2));
    const store = newStore();
    await pushCommitted(store, await openRun(dir), small);
    expect(await Promise.all([0, 1, 2].map(async (g) => (await indexOf(store, g)).run_records_kept))).toEqual([false, false, true]);
    expect((await unpacked(store, 1)).has(LOG)).toBe(false);
    expect((await unpacked(store, 2)).get(LOG)?.toString()).toBe(event(2));
  });

  it("are kept for a generation that is committed while an upload is going on", async () => {
    const dir = makeRun(root, 1);
    writeFileSync(join(dir, LOG), event(0));
    const store = newStore();
    let puts = 0;
    const slow = Object.assign(Object.create(store) as typeof store, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: async (key: string, body: Uint8Array) => {
        puts += 1;
        if (puts === 2) commit(dir, 1);
        if (puts === 3) commit(dir, 2);
        await store.putIfAbsent(key, body);
      },
    });
    await pushCommitted(slow, await openRun(dir), small);
    expect(await Promise.all([0, 1, 2].map(async (g) => (await indexOf(store, g)).run_records_kept))).toEqual([true, true, true]);
  });

  it("are not kept when a generation is committed while they are read", async () => {
    const dir = makeRun(root, 1);
    await keepRecords(dir, async () => (commit(dir, 1), growingFiles(dir)));
    expect(keptRecords(dir, 0)).toBeNull();
    expect(keptRecords(dir, 1)).toBeNull();
    const broken = Promise.reject(new Error("disk"));
    await expect(keepRecords(dir, () => broken)).rejects.toThrow("disk");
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
    const kept = keptRecords(dir, 0);
    await keepRecords(dir, () => growingFiles(dir, undefined, () => Promise.resolve())); // the older copy stays
    expect(keptRecords(dir, 0)).toEqual(kept);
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
      expect(await refusal(() => pushGeneration(store, run, 0, FIRST, SEGMENT))).toBe("index_invalid");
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
    ["public teams", { public_teams: { share_permille: 300 } }, "run_private"],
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
    ["a missing file", (dir: string) => rmSync(join(dir, "generations/g000000/learner-path.json")), "generation_changed"],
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
    const kept = ["native/host.json", "native/profile.json", "native/sheet-config.json", "native/a-later-record.json", "warm-start/records/battle.json", "warm-start/records/preview.json", "start-point/run-config.json", "start-point/learner.safetensors"];
    for (const path of kept) put(dir, path, "{}");
    put(dir, "native/.summary-g000001.json", "{}"); // being written: not kept, not refused
    const run = await openRun(dir);
    const store = newStore();
    await pushCommitted(store, run, small);
    expect((await indexOf(store, 0)).files.map((file) => file.path)).toEqual(expect.arrayContaining(kept));
    for (const path of ["teacher/x/stream.jsonl", "native/other.txt", "native/x/y.json", "notes.txt"]) {
      put(dir, path, "x");
      expect(await refusal(() => packGeneration(run, 0, FIRST)), path).toBe("run_file_unknown");
      rmSync(join(dir, path));
    }
  });

  it("a record that is too large", async () => {
    const dir = makeRun(root, 1);
    for (const path of ["native/profile.json", "native/g000000.json"]) {
      put(dir, path, Buffer.alloc(MAX_RECORD_BYTES + 1, "x"));
      expect(await refusal(async () => pushCommitted(newStore(), await openRun(dir), small)), path).toBe("record_too_large");
      rmSync(join(dir, path));
    }
  });

  it("any file that names a home directory, before anything of the generation is stored", async () => {
    // As Python's json.dumps and a careful writer would hide it.
    const text = '{"p":"\\u002fhome\\u002fada\\/x"}\n';
    for (const path of ["backend-events.jsonl", "metrics/g000000.json", "native/g000000.json", "native/profile.json", "warm-start/records/battle.json", "generations/g000000/manifest.json", "generations/g000000/episodes/a.json", "generations/g000000/stream.jsonl", "generations/g000000/learner-path.json"]) {
      removeDir(join(root, "run.push"));
      removeDir(join(root, "run"));
      const dir = makeRun(root, 1);
      if (path.endsWith("manifest.json")) {
        const manifest = JSON.parse(readFileSync(join(dir, path), "utf8")) as object;
        put(dir, path, JSON.stringify({ ...manifest, by: "/home/ada" }).replace("/home", "\\u002fhome"));
      } else put(dir, path, text);
      const store = newStore();
      expect(await refusal(async () => pushCommitted(store, await openRun(dir), small)), path).toBe("record_personal");
      expect(store.keys(), path).toEqual([]);
    }
  });

  it("a generation of another config, or a checkpoint that is not what its name says", async () => {
    const dir = makeRun(root, 1);
    const run = await openRun(dir);
    expect(await refusal(() => packGeneration({ ...run, configHash: "0".repeat(64) }, 0, FIRST))).toBe("generation_changed");
    const { checkpoints } = JSON.parse(readFileSync(join(dir, "generations/g000000/manifest.json"), "utf8")) as { checkpoints: { battle: string } };
    put(dir, `checkpoints/${checkpoints.battle}.safetensors`, "other");
    expect(await refusal(() => packGeneration(run, 0, FIRST))).toBe("generation_changed");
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

describe("two pushes of one run", () => {
  it("the second is refused while the first holds the lock, and goes on after it", () => {
    const dir = makeRun(root, 1);
    const unlock = lockPush(dir);
    expect(code(() => lockPush(dir))).toBe("push_running");
    unlock();
    lockPush(dir)();
  });

  it("the lock goes with a process that is killed", () => {
    const dir = makeRun(root, 1);
    const source = new URL("../src/run-archive-push.ts", import.meta.url).href;
    const killed = spawnSync(process.execPath, ["--input-type=module", "-e", `const { lockPush } = await import(${JSON.stringify(source)}); lockPush(${JSON.stringify(dir)}); process.stdout.write("held"); process.kill(process.pid, "SIGKILL");`], { encoding: "utf8" });
    expect([killed.stdout, killed.signal]).toEqual(["held", "SIGKILL"]);
    lockPush(dir)();
  });

  it("no push without a lock", () => {
    expect(code(() => lockPush(makeRun(root, 1), "no-such-command"))).toBe("lock_unavailable");
  });

  it("a kill between the new copy of the records and the end of the old one loses neither", async () => {
    const dir = makeRun(root, 1);
    writeFileSync(join(dir, "backend-events.jsonl"), event(0));
    await keepRecords(dir);
    const records = `${dir}.push/records`;
    expect(readdirSync(records)).toEqual(["g000000-000000"]);
    put(records, "g000000-000001/backend-events.jsonl", event(0) + event(1)); // as the kill leaves it
    put(records, ".partial-x/backend-events.jsonl", "");
    expect(keptRecords(dir, 0)?.get("backend-events.jsonl")?.toString()).toBe(event(0) + event(1));
    writeFileSync(join(dir, "backend-events.jsonl"), event(0) + event(1) + event(1));
    await keepRecords(dir);
    expect(readdirSync(records).sort()).toEqual([".partial-x", "g000000-000002"]);
    expect(await pushCommitted(newStore(), await openRun(dir), small)).toBe(0);
    expect(readdirSync(records)).toEqual([]);
  });
});
