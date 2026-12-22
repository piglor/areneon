import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { zstdCompressSync } from "node:zlib";
import type { InMemoryObjectStore } from "@areneon/object-store";
import { jcs, readRunArchiveIndex, type RunArchiveIndex } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { indexKey, openRun, partKey, RunArchiveError, sha256Of } from "../src/run-archive.ts";
import { pullRun, receiptFile } from "../src/run-archive-pull.ts";
import { pushCommitted, readPushState } from "../src/run-archive-push.ts";
import { commit, event, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir } from "./run-archive-support.ts";

const small = { segmentBytes: 1000 };
let root: string;
let out: string;
beforeEach(() => {
  root = scratchDir();
  out = join(root, "home", "run");
});
afterEach(() => removeDir(root));

const pull = (store: InMemoryObjectStore, provenance: (runDir: string, outDir: string) => void = () => undefined) => pullRun({ store, runKey: RUN_KEY, out, provenance });
async function refusal(store: InMemoryObjectStore, provenance?: () => void): Promise<string> {
  try {
    await pull(store, provenance);
  } catch (error) {
    if (!(error instanceof RunArchiveError)) throw error;
    // Nothing is left behind, not even a partial directory.
    expect(existsSync(join(root, "home")) ? readdirSync(join(root, "home")) : []).toEqual([]);
    return error.code;
  }
  return "none";
}
function tree(dir: string): Record<string, string> {
  return Object.fromEntries(
    readdirSync(dir, { recursive: true, withFileTypes: true })
      .filter((entry) => entry.isFile() && entry.name !== ".lock")
      .map((entry) => join(entry.parentPath, entry.name))
      .sort()
      .map((path) => [path.slice(dir.length + 1), sha256Of(readFileSync(path))]),
  );
}
async function pushed(generations: number, change: (dir: string) => void = () => undefined): Promise<{ dir: string; store: InMemoryObjectStore }> {
  const dir = makeRun(root, generations);
  change(dir);
  const store = newStore();
  await pushCommitted(store, await openRun(dir), small);
  return { dir, store };
}
/** The same objects, with one index rewritten (and what it says made canonical). */
async function doctored(store: InMemoryObjectStore, generation: number, change: (index: RunArchiveIndex, copy: InMemoryObjectStore) => void): Promise<InMemoryObjectStore> {
  const copy = newStore();
  for (const key of store.keys()) copy.seed(key, (await store.get(key)) as Uint8Array);
  const index = readRunArchiveIndex(JSON.parse(Buffer.from((await store.get(indexKey(RUN_KEY, generation))) as Uint8Array).toString()));
  change(index, copy);
  copy.seed(indexKey(RUN_KEY, generation), Buffer.from(jcs(index as never)));
  return copy;
}
const without = async (store: InMemoryObjectStore, gone: string): Promise<InMemoryObjectStore> => {
  const copy = newStore();
  for (const key of store.keys()) if (key !== gone) copy.seed(key, (await store.get(key)) as Uint8Array);
  return copy;
};

describe("pulling a run", () => {
  it("rebuilds the run directory byte for byte and leaves a receipt that names every object", async () => {
    const { dir, store } = await pushed(3, (at) => {
      writeFileSync(join(at, "backend-events.jsonl"), event(1) + event(2));
      put(at, "native/ledger-delta.json", '{"after_seq":2}');
      put(at, "native/g000001.json", "{}");
    });
    store.seed(partKey(RUN_KEY, "f".repeat(64)), new Uint8Array([1])); // left by a crashed push: ignored
    const seen: string[][] = [];
    const receipt = await pull(store, (runDir, outDir) => {
      seen.push(readdirSync(runDir).sort());
      mkdirSync(outDir);
    });
    expect(tree(out)).toEqual(tree(dir));
    expect(seen).toEqual([["backend-events.jsonl", "checkpoints", "generations", "metrics", "native", "run-config.json"]]);
    expect(receipt.objects).toEqual(store.keys());
    expect(receipt.index_hashes).toHaveLength(3);
    expect(JSON.parse(readFileSync(receiptFile(out), "utf8"))).toEqual(receipt);
    expect(readdirSync(join(root, "home")).sort()).toEqual(["run", "run.pull", "run.push"]);
  });

  it("lets a new machine go on: the next generation is all it pushes", async () => {
    const { dir, store } = await pushed(2);
    await pull(store);
    const run = await openRun(out);
    expect(readPushState(run)).toEqual(readPushState(await openRun(dir)));
    commit(out, 2);
    const before = store.keys().length;
    expect(await pushCommitted(store, run, small)).toBe(2);
    expect(store.keys().slice(0, 3)).toEqual([0, 1, 2].map((g) => indexKey(RUN_KEY, g)));
    expect(store.keys().length).toBeGreaterThan(before);
  });

  it("has the growing files as the newest generation has them", async () => {
    const dir = makeRun(root, 1);
    const store = newStore();
    const run = await openRun(dir);
    put(dir, "native/ledger-delta.json", '{"after_seq":0}');
    writeFileSync(join(dir, "backend-events.jsonl"), event(0));
    await pushCommitted(store, run, small);
    writeFileSync(join(dir, "native/ledger-delta.json"), '{"after_seq":9}');
    writeFileSync(join(dir, "backend-events.jsonl"), event(0) + event(1));
    commit(dir, 1);
    await pushCommitted(store, run, small); // the delta names an event the log does not have: left out
    await pull(store);
    expect(readFileSync(join(out, "backend-events.jsonl"), "utf8")).toBe(event(0) + event(1));
    expect(existsSync(join(out, "native/ledger-delta.json"))).toBe(false);
  });

  it("refuses an output that is there, and a bucket with nothing complete", async () => {
    const { store } = await pushed(1);
    await expect(pullRun({ store, runKey: RUN_KEY, out: root, provenance: () => undefined })).rejects.toThrow("already exists");
    expect(await refusal(newStore())).toBe("nothing_stored");
  });

  it("refuses a missing generation, an exchanged one and one of another config", async () => {
    const { store } = await pushed(3);
    expect(await refusal(await without(store, indexKey(RUN_KEY, 1)))).toBe("generation_gap");
    expect(await refusal(await doctored(store, 1, (index) => (index.previous_index_hash = "e".repeat(64))))).toBe("index_mismatch");
    expect(await refusal(await doctored(store, 2, (index) => (index.run_config_hash = "e".repeat(64))))).toBe("index_mismatch");
  });

  it("refuses an index that disappears after the listing", async () => {
    const { store } = await pushed(1);
    const vanishing = Object.assign(Object.create(store) as InMemoryObjectStore, { list: (prefix: string) => store.list(prefix), get: () => Promise.resolve(null) });
    expect(await refusal(vanishing)).toBe("generation_gap");
  });

  it("refuses a missing, changed or exchanged part", async () => {
    const { store } = await pushed(1);
    const part = store.keys().find((key) => key.includes("/parts/")) as string;
    expect(await refusal(await without(store, part))).toBe("part_missing");
    const changed = await without(store, part);
    changed.seed(part, new Uint8Array(((await store.get(part)) as Uint8Array).byteLength));
    expect(await refusal(changed)).toBe("part_mismatch");
    expect(await refusal(await doctored(store, 0, (index) => index.parts.splice(0, 2, index.parts[1] as never, index.parts[0])))).toBe("file_mismatch");
  });

  it("stops unpacking a part at the size its index states", async () => {
    const { store } = await pushed(1);
    for (const [length, name] of [[50_000_000, "more"], [10, "less"]] as const) {
      const bomb = zstdCompressSync(Buffer.alloc(length));
      const doctoredStore = await doctored(store, 0, (index, copy) => {
        const part = index.parts[0];
        part.sha256 = sha256Of(bomb);
        part.size = bomb.byteLength;
        copy.seed(partKey(RUN_KEY, part.sha256), bomb);
      });
      expect(await refusal(doctoredStore), name).toBe("part_mismatch");
    }
    const garbage = new Uint8Array([1, 2, 3]);
    const broken = await doctored(store, 0, (index, copy) => {
      Object.assign(index.parts[0], { sha256: sha256Of(garbage), size: 3 });
      copy.seed(partKey(RUN_KEY, sha256Of(garbage)), garbage);
    });
    expect(await refusal(broken)).toBe("part_mismatch");
  });

  it("refuses an index with an unsafe path before anything is written", async () => {
    const { store } = await pushed(1);
    const text = Buffer.from((await store.get(indexKey(RUN_KEY, 0))) as Uint8Array).toString();
    const unsafe = await without(store, indexKey(RUN_KEY, 0));
    unsafe.seed(indexKey(RUN_KEY, 0), Buffer.from(text.replace("generations/g000000/empty.txt", "generations/g000000/../../../empty.txt")));
    expect(await refusal(unsafe)).toBe("index_invalid");
  });

  it("refuses a run that does not pass the provenance check", async () => {
    const { store } = await pushed(1);
    const fail = (): void => {
      throw new Error("detail");
    };
    expect(await refusal(store, fail)).toBe("provenance_failed");
  });

  it("reports a disk it cannot write to in fixed words", async () => {
    const { store } = await pushed(1);
    writeFileSync(join(root, "home"), "a file where the directory would go");
    await expect(pull(store)).rejects.toThrow("could not be written");
  });
});
