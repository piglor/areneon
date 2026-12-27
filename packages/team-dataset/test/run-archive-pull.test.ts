import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { zstdCompressSync, zstdDecompressSync } from "node:zlib";
import type { InMemoryObjectStore } from "@areneon/object-store";
import { jcs, readRunArchiveIndex, type RunArchiveIndex, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { indexKey, openRun, partKey, RunArchiveError, sha256Of, stopKey, watchKey } from "../src/run-archive.ts";
import { isBulkFile, oldestWhole, type PullInput, pullRun, receiptFile } from "../src/run-archive-pull.ts";
import { pushCommitted, readPushState } from "../src/run-archive-push.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { countRefused, isWithoutGames, leftOutFile, noteWithoutGames } from "../src/run-archive-without-games.ts";
import { commit, CONFIG_HASH, event, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, stopRecord, tinyConfig, watchState } from "./run-archive-support.ts";

const small = { segmentBytes: 1000 };
let root: string;
let out: string;
beforeEach(() => {
  root = scratchDir();
  out = join(root, "home", "run");
});
afterEach(() => removeDir(root));

const pull = (store: InMemoryObjectStore, change: Partial<PullInput> = {}) => pullRun({ store, runKey: RUN_KEY, out, provenance: () => undefined, sheetConfig: () => "", ...change });
async function refusal(store: InMemoryObjectStore, change: Partial<PullInput> = {}): Promise<string> {
  try {
    await pull(store, change);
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
/** What the push command does with what there is now. */
async function push(store: InMemoryObjectStore, dir: string): Promise<number | null> {
  const run = await openRun(dir);
  const watch = await WatchLog.open(store, run);
  await watch.push();
  return pushCommitted(store, run, { ...small, watch: watch.newest?.sequence ?? null });
}
async function pushed(generations: number, change: (dir: string) => void = () => undefined): Promise<{ dir: string; store: InMemoryObjectStore }> {
  for (const name of ["run", "run.push", "run.watch"]) removeDir(join(root, name));
  const dir = makeRun(root, generations);
  put(`${dir}.watch`, "watch.json", watchState());
  change(dir);
  const store = newStore();
  await push(store, dir);
  return { dir, store };
}
/** The same objects, with one index rewritten (and what it says made canonical). */
const refusalText = async (store: InMemoryObjectStore): Promise<string> => pull(store).then(() => "", (error: Error) => error.message);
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
    const provenance = (runDir: string, outDir: string): void => {
      seen.push(readdirSync(runDir).sort());
      mkdirSync(outDir);
    };
    const receipt = await pull(store, { provenance });
    expect(tree(out)).toEqual(tree(dir));
    expect(seen).toEqual([["backend-events.jsonl", "checkpoints", "generations", "metrics", "native", "run-config.json"]]);
    expect(receipt.objects).toEqual(store.keys());
    expect(receipt.index_hashes).toHaveLength(3);
    expect(JSON.parse(readFileSync(receiptFile(out), "utf8"))).toEqual(receipt);
    expect(readdirSync(join(root, "home")).sort()).toEqual(["run", "run.pull", "run.push", "run.watch"]);
  });

  it("lets a new machine go on: the next generation is all it pushes, and the hours go on", async () => {
    const { dir, store } = await pushed(2);
    await pull(store);
    expect(readPushState(await openRun(out))).toEqual(readPushState(await openRun(dir)));
    commit(out, 2);
    put(`${out}.watch`, "watch.json", watchState({ judged_generation: 2, used_seconds: 90 }));
    const before = store.keys();
    expect(await push(store, out)).toBe(2);
    const added = store.keys().filter((key) => !before.includes(key) && !key.includes("/parts/"));
    expect(added).toEqual([indexKey(RUN_KEY, 2), watchKey(RUN_KEY, 1)]);
  });

  it("carries the accepted stops to the new machine, and a third one gets the same from there", async () => {
    const { dir, store } = await pushed(2);
    const record = JSON.parse(stopRecord()) as object;
    put(`${dir}.watch`, "accepted-stop-1.json", JSON.stringify({ ...record, collapse_check: { spread: 0.25 } }));
    put(`${dir}.watch`, "accepted-stop-2.json", stopRecord());
    await push(store, dir);
    const accepted = (at: string): string[] => [1, 2].map((n) => readFileSync(join(`${at}.watch`, `accepted-stop-${n}.json`), "utf8"));
    await pull(store, { toGoOn: true });
    expect(accepted(out)[0]).toBe(accepted(dir)[0]);
    expect(JSON.parse(accepted(out)[1] as string)).toEqual(record);
    put(`${out}.watch`, "watch.json", watchState({ judged_generation: 2, used_seconds: 90 }));
    await push(store, out);
    const third = join(root, "third", "run");
    await pull(store, { out: third });
    expect(accepted(third)).toEqual(accepted(out));
  });

  it("carries a stop to the new machine, and refuses records of the watchdog that are missing or do not hold together", async () => {
    const { dir, store } = await pushed(2);
    put(`${dir}.watch`, "stop.json", stopRecord());
    await push(store, dir);
    commit(dir, 2);
    await push(store, dir); // this generation knows of the stop
    await pull(store);
    expect(JSON.parse(readFileSync(join(`${out}.watch`, "stop.json"), "utf8"))).toEqual(JSON.parse(stopRecord()));
    removeDir(join(root, "home"));
    const torn = await without(store, watchKey(RUN_KEY, 1));
    torn.seed(watchKey(RUN_KEY, 1), new Uint8Array([1]));
    expect(await refusal(torn)).toBe("watch_invalid"); // never the older one instead
    let gone = store;
    for (const key of [watchKey(RUN_KEY, 1), stopKey(RUN_KEY, 1)]) gone = await without(gone, key);
    expect(await refusal(gone)).toBe("watch_invalid"); // both copies of the stop are gone, and a generation knew of it
    const never = await pushed(1, (at) => removeDir(`${at}.watch`));
    expect(await refusal(never.store)).toBe("watch_missing");
  });

  it("gives a run to look at without the watchdog's records, and nobody can start it", async () => {
    const { store } = await pushed(1, (at) => removeDir(`${at}.watch`));
    await pull(store, { readOnly: true });
    expect(readdirSync(`${out}.watch`)).toEqual(["watch.json"]);
    expect(readFileSync(join(`${out}.watch`, "watch.json"), "utf8")).toBe('{"read_only":true}');
  });

  it("leaves the bulk files out of a slim pull, reads no part that holds nothing else, and says so", async () => {
    const { dir, store } = await pushed(3);
    const read: string[] = [];
    const counting = Object.assign(Object.create(store) as InMemoryObjectStore, { list: (prefix: string) => store.list(prefix), get: (key: string) => (read.push(key), store.get(key)) });
    const receipt = await pull(counting, { slim: true, provenance: () => { throw new Error("a slim copy has none"); } });
    const files = (at: string): string[] => (readdirSync(at, { recursive: true, withFileTypes: true })).filter((entry) => entry.isFile()).map((entry) => join(entry.parentPath, entry.name).slice(at.length + 1)).sort();
    const { checkpoints } = JSON.parse(readFileSync(join(dir, "generations/g000002/manifest.json"), "utf8")) as { checkpoints: Record<string, string> };
    const pair = Object.values(checkpoints).map((id) => `checkpoints/${id}.safetensors`);
    const kept = files(dir).filter((path) => path !== ".lock" && !/stream\.jsonl|episodes\//.test(path) && (!path.startsWith("checkpoints/") || pair.includes(path)));
    expect(files(out)).toEqual(kept);
    for (const path of kept) expect(readFileSync(join(out, path)).equals(readFileSync(join(dir, path))), path).toBe(true);
    const parts = store.keys().filter((key) => key.includes("/parts/"));
    expect(read.filter((key) => key.includes("/parts/")).length).toBeLessThan(parts.length);
    const missing = files(dir).filter((path) => path !== ".lock" && !kept.includes(path));
    expect(receipt).toMatchObject({ slim: true, read_only: true, left_out: { files: missing.length, bytes: missing.reduce((sum, path) => sum + readFileSync(join(dir, path)).byteLength, 0) } });
    expect(readFileSync(join(`${out}.pull`, "watch/000000.json")).equals(Buffer.from((await store.get(watchKey(RUN_KEY, 0))) as Uint8Array))).toBe(true);
    expect(readFileSync(join(`${out}.watch`, "watch.json"), "utf8")).toBe('{"read_only":true}');
    expect(existsSync(join(`${out}.push`, "state.json"))).toBe(false);
    await expect(push(newStore(), out)).rejects.toThrow(RunArchiveError); // and it is no source of an archive either
  });

  it("leaves only the bulk files of older generations out of a pull to go on, and is a run to go on with", async () => {
    const { dir, store } = await pushed(3);
    const receipt = await pull(store, { toGoOn: true, provenance: () => { throw new Error("it needs every generation whole"); } });
    const files = (at: string): string[] => readdirSync(at, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile() && entry.name !== ".lock").map((entry) => join(entry.parentPath, entry.name).slice(at.length + 1)).sort();
    const missing = files(dir).filter((path) => isBulkFile(path) && !path.startsWith("generations/g000002/"));
    expect(missing.length).toBeGreaterThan(2);
    expect(files(out)).toEqual(files(dir).filter((path) => !missing.includes(path)));
    for (const path of files(out)) expect(readFileSync(join(out, path)).equals(readFileSync(join(dir, path))), path).toBe(true);
    expect(receipt).toMatchObject({ slim: false, read_only: false, to_go_on: true, left_out: { files: missing.length } });
    commit(out, 3); // it plays on, and the push goes on from what the pull confirmed
    await push(store, out);
    expect(store.keys()).toContain(indexKey(RUN_KEY, 3));
  });

  it("rebuilds a run that was stored without its games, with the list of what it lacks, and goes on so", async () => {
    const refusals = { "game-3-aa.json": '{"cause":"candidate_list","game":3}', "game-3-bb.json": '{"cause":"candidate_list","game":3}', "game-5-cc.json": '{"cause":"refused_choice","game":5}', "game-6-dd.json": '{"cause":"other","game":6}' };
    const { dir, store } = await pushed(2, (at) => {
      noteWithoutGames(at);
      const own = "generations/g000001";
      const manifest = JSON.parse(readFileSync(join(at, own, "manifest.json"), "utf8")) as { files: Record<string, string> };
      for (const [name, text] of Object.entries(refusals)) manifest.files[`refused-games/${name}`] = put(at, `${own}/refused-games/${name}`, text);
      put(at, `${own}/manifest.json`, JSON.stringify(manifest));
    });
    expect(countRefused(join(dir, "generations/g000001"))).toEqual({ refused_choice: 1, wrong_list: 1 });
    const provenance = (run: string): void => expect(existsSync(leftOutFile(run))).toBe(true);
    const receipt = await pull(store, { provenance });
    const isGame = (path: string): boolean => /\/(episodes|refused-games)\/|\/stream\.jsonl$/.test(path);
    expect(tree(out)).toEqual(Object.fromEntries(Object.entries(tree(dir)).filter(([path]) => !isGame(path))));
    expect(receipt.left_out?.files).toBe(8);
    const { format, generations } = JSON.parse(readFileSync(leftOutFile(out), "utf8")) as { format: string; generations: Record<string, { files: Record<string, string>; refused_games: object }> };
    expect(format).toBe("run-left-out/1");
    expect(generations["0"]?.refused_games).toEqual({ refused_choice: 0, wrong_list: 0 });
    expect(generations["1"]?.refused_games).toEqual({ refused_choice: 1, wrong_list: 1 });
    const { files } = JSON.parse(readFileSync(join(out, "generations/g000001/manifest.json"), "utf8")) as { files: Record<string, string> };
    expect(generations["1"]?.files).toEqual(Object.fromEntries(Object.entries(files).filter(([path]) => isGame(`/${path}`))));
    expect(isWithoutGames(out)).toBe(true);
    commit(out, 2);
    await push(store, out);
    const third = readRunArchiveIndex(JSON.parse(Buffer.from((await store.get(indexKey(RUN_KEY, 2))) as Uint8Array).toString()));
    expect(third.left_out?.files.map(({ path }) => path)).toEqual(["generations/g000002/episodes/a.json", "generations/g000002/stream.jsonl"]);
    removeDir(join(root, "home"));
    expect((await pull(store, { toGoOn: true })).left_out?.files).toBeGreaterThan(8);
  });

  it.each([
    ["only that generation is stored", 1, {}],
    ["only that generation is pulled", 2, { toGeneration: 0, readOnly: true }],
  ])("keeps the rule when a run's first generation, which has no games, is all there is: %s", async (_, generations, asked) => {
    const { store } = await pushed(generations, (at) => {
      noteWithoutGames(at);
      removeDir(join(at, "generations/g000000"));
      commit(at, 0, { games: false });
    });
    expect((await pull(store, asked)).left_out).toEqual({ files: 0, bytes: 0 });
    expect(isWithoutGames(out)).toBe(true);
    expect(JSON.parse(readFileSync(leftOutFile(out), "utf8"))).toMatchObject({ generations: { 0: { files: {} } } });
    if (generations > 1) return;
    commit(out, 1);
    await push(store, out);
    const index = readRunArchiveIndex(JSON.parse(Buffer.from((await store.get(indexKey(RUN_KEY, 1))) as Uint8Array).toString()));
    expect(index.files.filter(({ path }) => /episodes|stream/.test(path))).toEqual([]);
    expect(index.left_out?.files).toHaveLength(2);
  });

  it("does not store a file without the games when it is not known what it holds", async () => {
    const strange = (at: string): void => {
      noteWithoutGames(at);
      const manifest = JSON.parse(readFileSync(join(at, "generations/g000000/manifest.json"), "utf8")) as { files: Record<string, string> };
      manifest.files["replays.json"] = put(at, "generations/g000000/replays.json", "{}");
      put(at, "generations/g000000/manifest.json", JSON.stringify(manifest));
    };
    await expect(pushed(1, strange)).rejects.toMatchObject({ code: "games_file_unknown" });
  });

  it.each([
    ["without search distillation", undefined, 9],
    ["with the labels of one generation", 1, 9],
    ["with the labels of four generations", 4, 7], // generation 10 trains on the labels of 7 to 10
    ["with more labels than there are generations", 20, -9],
  ])("keeps every generation whole that the next one reads, %s", (_, aggregate_generations, oldest) => {
    const ppo = aggregate_generations === undefined ? {} : { search_distill: { aggregate_generations } };
    expect(oldestWhole(10, { ppo } as unknown as TrainingRunConfig)).toBe(oldest);
  });

  it("still finds a changed byte in what a slim pull keeps", async () => {
    const { store } = await pushed(1);
    const forged = await doctored(store, 0, (copy) => void Object.assign(copy.files.find((file) => file.path.endsWith("manifest.json")) as object, { sha256: "0".repeat(64) }));
    expect(await refusal(forged, { slim: true })).toBe("file_mismatch");
  });

  it("refuses to go on from a generation without the run's records, and goes back only to one that is named", async () => {
    const dir = makeRun(root, 1);
    put(`${dir}.watch`, "watch.json", watchState());
    writeFileSync(join(dir, "backend-events.jsonl"), event(0));
    const store = newStore();
    await push(store, dir);
    for (const g of [1, 2, 3]) commit(dir, g); // the push was not running
    writeFileSync(join(dir, "backend-events.jsonl"), event(0) + event(3));
    await push(store, dir);
    let cut = store;
    cut = await without(cut, indexKey(RUN_KEY, 3)); // and the machine was lost before the last one was through
    await expect(pull(cut)).rejects.toThrow("the newest older one that has them is generation 0: give --to-generation 0 to go back to it");
    expect(await refusal(cut, { toGeneration: 1 })).toBe("records_missing");
    expect(await refusal(cut, { toGeneration: 9 })).toBe("nothing_stored");
    const receipt = await pull(cut, { toGeneration: 0 });
    expect(receipt.index_hashes).toHaveLength(1);
    expect(readdirSync(join(out, "generations"))).toEqual(["g000000"]);
    expect(readFileSync(join(out, "backend-events.jsonl"), "utf8")).toBe(event(0));
    removeDir(join(root, "home"));
    await pull(cut, { readOnly: true });
    expect(existsSync(join(out, "backend-events.jsonl"))).toBe(false);
    removeDir(join(root, "home"));
    const late = await pushed(3); // the push was started only after generation 2
    expect(await refusalText(await without(late.store, indexKey(RUN_KEY, 2)))).toContain("no older generation has them");
  });

  it("holds the archived config to the run and the hash the indexes name", async () => {
    const other = { ...tinyConfig(), lineage_id: "another-lineage" };
    const { store } = await pushed(1, (at) => {
      put(at, "run-config.json", JSON.stringify(other));
      const path = join(at, "generations/g000000/manifest.json");
      writeFileSync(path, readFileSync(path, "utf8").replace(CONFIG_HASH, "e".repeat(64)));
    }).catch(() => ({ store: null }));
    expect(store).toBeNull(); // the push makes no such archive
    const good = (await pushed(1)).store;
    const index = readRunArchiveIndex(JSON.parse(Buffer.from((await good.get(indexKey(RUN_KEY, 0))) as Uint8Array).toString()));
    const bytes = Buffer.concat(await Promise.all(index.parts.map(async (part) => zstdDecompressSync((await good.get(partKey(RUN_KEY, part.sha256))) as Uint8Array))));
    for (const change of [{ lineage_id: "another-lineage" }, { seeds: { ...(tinyConfig().seeds as object), run_key: "another-run" } }]) {
      const text = Buffer.from(JSON.stringify({ ...tinyConfig(), ...change }));
      const at = index.files.findIndex((file) => file.path === "run-config.json");
      const start = index.files.slice(0, at).reduce((sum, file) => sum + file.size, 0);
      const whole = Buffer.concat([bytes.subarray(0, start), text, bytes.subarray(start + (index.files[at] as { size: number }).size)]);
      const part = zstdCompressSync(whole);
      const forged = await doctored(good, 0, (copy, store2) => {
        Object.assign(copy.files[at] as object, { size: text.byteLength, sha256: sha256Of(text) });
        copy.segment_size = whole.byteLength;
        copy.parts = [{ sha256: sha256Of(part), size: part.byteLength, raw_size: whole.byteLength }];
        store2.seed(partKey(RUN_KEY, sha256Of(part)), part);
      });
      expect(await refusal(forged), JSON.stringify(change)).toBe("config_mismatch");
    }
  });

  it("makes the sheet configuration again and compares it", async () => {
    const { store } = await pushed(1, (at) => put(at, "native/sheet-config.json", '{"prior":"x"}\n'));
    expect(await refusal(store, { sheetConfig: () => '{"prior":"y"}\n' })).toBe("sheet_config_mismatch");
    const asked: string[] = [];
    await pull(store, { sheetConfig: (config) => (asked.push(config.seeds.run_key), '{"prior":"x"}\n') });
    expect(asked).toEqual([RUN_KEY]);
  });

  it("has the changing files as the newest generation has them", async () => {
    const dir = makeRun(root, 1);
    put(`${dir}.watch`, "watch.json", watchState());
    const store = newStore();
    put(dir, "native/own-model-check.json", "{}");
    writeFileSync(join(dir, "backend-events.jsonl"), event(0));
    await push(store, dir);
    rmSync(join(dir, "native/own-model-check.json"));
    writeFileSync(join(dir, "backend-events.jsonl"), event(0) + event(1));
    commit(dir, 1);
    await push(store, dir);
    await pull(store);
    expect(readFileSync(join(out, "backend-events.jsonl"), "utf8")).toBe(event(0) + event(1));
    expect(existsSync(join(out, "native/own-model-check.json"))).toBe(false);
  });

  it("refuses an output that is there, and a bucket with nothing complete", async () => {
    const { store } = await pushed(1);
    await expect(pull(store, { out: root })).rejects.toThrow("already exists");
    for (const suffix of [".pull", ".push", ".watch"]) {
      put(out + suffix, "x", "");
      await expect(pull(store)).rejects.toThrow(`in the way: run${suffix}`);
      removeDir(out + suffix);
    }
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
    unsafe.seed(indexKey(RUN_KEY, 0), Buffer.from(text.replace("generations/g000000/learner-path.json", "generations/g000000/../../../learner-path.json")));
    expect(await refusal(unsafe)).toBe("index_invalid");
  });

  it("refuses a run that does not pass the provenance check", async () => {
    const { store } = await pushed(1);
    const fail = (): void => {
      throw new Error("detail");
    };
    expect(await refusal(store, { provenance: fail })).toBe("provenance_failed");
  });

  it("reports a disk it cannot write to in fixed words", async () => {
    const { store } = await pushed(1);
    writeFileSync(join(root, "home"), "a file where the directory would go");
    await expect(pull(store)).rejects.toThrow("could not be written");
  });
});
