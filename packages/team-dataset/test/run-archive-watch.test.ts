import { existsSync, readFileSync, renameSync, rmSync } from "node:fs";
import { join } from "node:path";
import { InMemoryObjectStore, type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import type { RunWatchRecord } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { acceptedStopKey, type ArchivedRun, openRun, runArchiveLayout, RunArchiveError, sha256Of, stopKey, watchKey } from "../src/run-archive.ts";
import { stopStoredFile, storedAcceptedStops, storedChain, storedWatch, WATCH_SECONDS, watchedFile, WatchLog, writeWatch } from "../src/run-archive-watch.ts";
import { CONFIG_HASH, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir } from "./run-archive-support.ts";

let root: string;
let run: ArchivedRun;
let store: InMemoryObjectStore;
beforeEach(async () => {
  root = scratchDir();
  run = await openRun(makeRun(root, 1));
  store = newStore();
});
afterEach(() => removeDir(root));

// As `areneon_ml.loop.watchdog` writes them.
const STATE = {
  calibrated: true,
  heartbeat_unix: 1_800_000_000,
  judged_generation: 26,
  limits_hash: "b".repeat(64),
  metrics_missed: 1,
  pid: 4242,
  plateau: { done: 25, missed: 0, results: [[25, 515_000]] },
  started: { boot: "x", mark: "y", pid: 1, ticks: 2 },
  used_seconds: 7200,
};
const STOP = { cause: "collapse", committed_generations: 27, format: "run-stop/1", generation: 26, limits_hash: "b".repeat(64), used_seconds: 7205 };
const folder = (): string => `${run.dir}.watch`;
const watch = (change: object = {}): void => void put(folder(), "watch.json", JSON.stringify({ ...STATE, ...change }));
const stop = (change: object = {}): void => void put(folder(), "stop.json", JSON.stringify({ ...STOP, ...change }));
const accept = (n: number): void => renameSync(join(folder(), "stop.json"), join(folder(), `accepted-stop-${n}.json`));
const code = async (action: () => Promise<unknown>): Promise<string> => action().then(() => "none", (error: unknown) => (error instanceof RunArchiveError ? error.code : String(error)));
const stored = (known: number | null = null, from: ObjectStore = store): Promise<RunWatchRecord | null> => storedWatch(from, RUN_KEY, CONFIG_HASH, known);
/** The objects but for these, or with these bytes instead. */
const altered = async (change: Record<string, Uint8Array | null>): Promise<InMemoryObjectStore> => {
  const other = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
  for (const key of store.keys()) if (!(key in change)) other.seed(key, (await store.get(key)) as Uint8Array);
  for (const [key, bytes] of Object.entries(change)) if (bytes !== null) other.seed(key, bytes);
  return other;
};
const failing = (error: ObjectStoreError, when: (key: string) => boolean): ObjectStore =>
  Object.assign(Object.create(store) as ObjectStore, { list: (prefix: string) => store.list(prefix), get: (key: string) => store.get(key), putIfAbsent: (key: string, body: Uint8Array) => (when(key) ? Promise.reject(error) : store.putIfAbsent(key, body)) });

describe("what the watchdog knows, in the bucket", () => {
  it("is nothing before there is a watchdog", async () => {
    const log = await WatchLog.open(store, run);
    await log.push();
    expect([log.newest, await stored(), store.keys()]).toEqual([null, null, []]);
  });

  it("is stored when something is new, and otherwise once in a while for the hours", async () => {
    const log = await WatchLog.open(store, run);
    const next = async (change: object): Promise<number | undefined> => (watch(change), await log.push(), log.newest?.sequence);
    expect(await next({})).toBe(0);
    expect(await next({ used_seconds: 7200 + WATCH_SECONDS - 1, heartbeat_unix: 1, pid: 7 })).toBe(0);
    expect(await next({ used_seconds: 7200 + WATCH_SECONDS })).toBe(1);
    expect(await next({ used_seconds: 7200 + WATCH_SECONDS + 1, judged_generation: 27 })).toBe(2);
    expect(await stored(2)).toEqual(log.newest);
    expect(await code(() => stored(3))).toBe("watch_invalid"); // an archived generation knew of one more
    expect((await WatchLog.open(store, run)).newest).toEqual(log.newest); // a push that starts again goes on from there
  });

  it("stores a stop twice, reads both back, and only then says it is safe", async () => {
    watch();
    const log = await WatchLog.open(store, run);
    await log.push();
    expect(existsSync(stopStoredFile(run.dir))).toBe(false);
    stop();
    for (const key of [stopKey(RUN_KEY, 1), watchKey(RUN_KEY, 1)]) {
      const broken = await WatchLog.open(failing(new ObjectStoreError("unavailable"), (k) => k === key), run);
      expect(await code(() => broken.push())).toContain("could not be reached");
      expect(existsSync(stopStoredFile(run.dir))).toBe(false);
    }
    // The copy is there and the record is not: it is the newest record all the same, and is written again.
    expect((await stored())?.stop?.cause).toBe("collapse");
    const again = await WatchLog.open(store, run);
    await again.push();
    expect(again.newest).toMatchObject({ sequence: 1, used_seconds: 7205, stop: { cause: "collapse", generation: 26, committed_generations: 27, used_seconds: 7205 } });
    expect(await store.get(watchKey(RUN_KEY, 1))).toEqual(await store.get(stopKey(RUN_KEY, 1)));
    const said = JSON.parse(readFileSync(stopStoredFile(run.dir), "utf8")) as object;
    expect(said).toEqual({ format: "run-stop-stored/1", stop_sha256: sha256Of(readFileSync(join(folder(), "stop.json"))) });
  });

  it("does not take a stop for safe that the bucket gives back otherwise", async () => {
    watch();
    stop();
    const lying = Object.assign(Object.create(store) as ObjectStore, { list: (prefix: string) => store.list(prefix), putIfAbsent: (key: string, body: Uint8Array) => store.putIfAbsent(key, body), get: () => Promise.resolve(new Uint8Array([1])) });
    const log = await WatchLog.open(store, run);
    Object.assign(store, { get: lying.get });
    expect(await code(() => log.push())).toBe("watch_invalid");
    expect(existsSync(stopStoredFile(run.dir))).toBe(false);
  });

  it("lets go of a stop when it was accepted, also of one that was never stored", async () => {
    watch();
    stop();
    const log = await WatchLog.open(store, run);
    await log.push();
    rmSync(join(folder(), "stop.json")); // taken away without a word
    expect(await code(() => log.push())).toBe("watch_invalid");
    stop();
    accept(1);
    await log.push();
    expect(log.newest).toMatchObject({ sequence: 1, stops_accepted: 1 });
    expect(log.newest?.stop).toBeUndefined();
    stop({ cause: "disk", used_seconds: 7300 });
    accept(2); // before the push saw it
    await log.push();
    expect(log.newest).toMatchObject({ sequence: 3, stops_accepted: 2, used_seconds: 7300 });
    expect(await store.list(`results/${RUN_KEY}/stops/`)).toEqual([stopKey(RUN_KEY, 0), stopKey(RUN_KEY, 2)]);
    expect(await stored()).toEqual(log.newest);
    put(folder(), "accepted-stop-9.json", "{}");
    expect(await code(() => log.push())).toBe("watch_invalid");
  });

  it("notices when the last record with the stop is gone, or either copy of it", async () => {
    watch();
    const log = await WatchLog.open(store, run);
    await log.push();
    stop();
    await log.push();
    watch({ used_seconds: 7206, judged_generation: 27 });
    await log.push();
    const [first, second] = [await store.get(watchKey(RUN_KEY, 0)), await store.get(watchKey(RUN_KEY, 1))] as [Uint8Array, Uint8Array];
    for (const change of [{ [stopKey(RUN_KEY, 1)]: null }, { [stopKey(RUN_KEY, 1)]: first }, { [watchKey(RUN_KEY, 1)]: null }, { [watchKey(RUN_KEY, 1)]: null, [watchKey(RUN_KEY, 2)]: null, [watchKey(RUN_KEY, 0)]: null }, { [stopKey(RUN_KEY, 0)]: first }, { [watchKey(RUN_KEY, 2)]: new Uint8Array([1]) }]) {
      const other = await altered(change);
      expect(await code(() => stored(null, other)), Object.keys(change).join()).toBe("watch_invalid");
    }
    // Every record from the stop on is gone, and its copy still tells of it.
    const cut = await altered({ [watchKey(RUN_KEY, 1)]: null, [watchKey(RUN_KEY, 2)]: null });
    expect((await stored(null, cut))?.stop?.cause).toBe("collapse");
    expect(sha256Of(second)).toBe(sha256Of((await cut.get(stopKey(RUN_KEY, 1))) as Uint8Array));
  });

  it("makes the watchdog's files again on another machine, with nothing of the old one", async () => {
    watch();
    stop({ cause: "forfeits" });
    accept(1);
    stop();
    const log = await WatchLog.open(store, run);
    await log.push();
    const next = { ...run, dir: join(root, "elsewhere") };
    writeWatch(`${next.dir}.watch`, await stored());
    const { heartbeat_unix: _beat, pid: _pid, started: _started, ...kept } = STATE;
    expect(JSON.parse(readFileSync(join(`${next.dir}.watch`, "watch.json"), "utf8"))).toEqual({ ...kept, stops: 2, used_seconds: 7205 });
    expect(JSON.parse(readFileSync(watchedFile(run.dir), "utf8"))).toEqual({ format: "run-watched/1", stops: 2, used_seconds: 7205 });
    expect(JSON.parse(readFileSync(join(`${next.dir}.watch`, "stop.json"), "utf8"))).toEqual(STOP);
    const there = await WatchLog.open(store, next); // the same state: nothing new to say yet
    await there.push();
    expect(there.newest).toEqual(log.newest);
  });

  describe("a stop that was accepted", () => {
    const CHECK = { format: "collapse-check/1", generations: [{ generation: 26, report: { value_sd: 0.25 } }] };
    const file = (n: number, dir = folder()): string => readFileSync(join(dir, `accepted-stop-${n}.json`), "utf8");
    /** The files another machine gets from these objects. */
    const pulled = async (from: ObjectStore, name: string): Promise<(n: number) => string> => {
      const chain = await storedChain(from, RUN_KEY, CONFIG_HASH, null);
      const dir = join(root, name);
      writeWatch(dir, chain.at(-1) as RunWatchRecord, await storedAcceptedStops(from, chain));
      return (n) => file(n, dir);
    };
    let kept: string;
    beforeEach(async () => {
      watch();
      const log = await WatchLog.open(store, run);
      stop({ cause: "disk" });
      await log.push();
      accept(1);
      stop({ cause: "collapse_unchecked", collapse_check: CHECK });
      accept(2); // before the push saw it
      stop({ cause: "forfeits" });
      await log.push();
      kept = acceptedStopKey(RUN_KEY, sha256Of(readFileSync(join(folder(), "accepted-stop-2.json"))));
    });

    it("comes back with its cause, and byte for byte when it holds a check made by hand", async () => {
      const there = await pulled(store, "next.watch");
      expect(JSON.parse(there(1))).toEqual({ ...STOP, cause: "disk" });
      expect(there(2)).toBe(file(2));
      expect(JSON.parse(readFileSync(join(root, "next.watch/stop.json"), "utf8"))).toEqual({ ...STOP, cause: "forfeits" });
      expect(store.keys()).toContain(kept);
      const count = store.keys().length;
      await (await WatchLog.open(store, run)).push(); // nothing new to say
      expect(store.keys()).toHaveLength(count);
    });

    it("comes back without the check when that file is gone or is another one", async () => {
      const plain = { ...STOP, cause: "collapse_unchecked" };
      for (const [name, bytes] of [["gone", null], ["other", new TextEncoder().encode(file(2).replace("0.25", "0.75"))]] as const) {
        const there = await pulled(await altered({ [kept]: bytes }), `${name}.watch`);
        expect(JSON.parse(there(2)), name).toEqual(plain);
      }
    });

    it("comes back as it was stored when the kept file names another cause", async () => {
      stop({ cause: "forfeits", committed_generations: 27, collapse_check: CHECK });
      put(folder(), "stop.json", readFileSync(join(folder(), "stop.json"), "utf8").replace("forfeits", "disk"));
      accept(3);
      await (await WatchLog.open(store, run)).push();
      expect(JSON.parse((await pulled(store, "changed.watch"))(3))).toEqual({ ...STOP, cause: "forfeits" });
    });

    it("says only that it was accepted when no record has its cause", () => {
      const record = { ...STATE, stops_accepted: 1, plateau: { done: 0, missed: 0, results: [] } } as unknown as RunWatchRecord;
      writeWatch(join(root, "bare.watch"), record);
      expect(JSON.parse(file(1, join(root, "bare.watch")))).toEqual({ accepted: true });
    });
  });

  it("leaves a state the watchdog does not start from when there is no record", () => {
    writeWatch(join(root, "x.watch"), null);
    expect(JSON.parse(readFileSync(join(root, "x.watch/watch.json"), "utf8"))).toEqual({ read_only: true });
    expect(existsSync(join(root, "x.watch/stop.json"))).toBe(false);
  });

  it("refuses a state that cannot be read, other limits, or fewer hours than were used", async () => {
    watch();
    const log = await WatchLog.open(store, run);
    await log.push();
    for (const change of [{ limits_hash: "c".repeat(64) }, { used_seconds: 10, judged_generation: 27 }, { plateau: null }, { used_seconds: "x" }]) {
      watch(change);
      expect(await code(() => log.push()), JSON.stringify(change)).toBe("watch_invalid");
    }
    put(folder(), "watch.json", "{");
    expect(await code(() => log.push())).toBe("watch_invalid");
    expect(store.keys()).toHaveLength(1);
  });

  it("refuses the records of another run or config, and says so when another machine writes for the same run", async () => {
    watch();
    const [one, other] = [await WatchLog.open(store, run), await WatchLog.open(store, run)];
    await one.push();
    expect(await code(() => storedWatch(store, RUN_KEY, "0".repeat(64), null))).toBe("watch_invalid");
    watch({ judged_generation: 27 });
    expect(await code(() => other.push())).toBe("watch_invalid"); // number 0 is taken by something else
    watch();
    const late = await WatchLog.open(failing(new ObjectStoreError("exists"), () => true), run); // the answer was lost, the object is there
    await late.push();
    expect(late.newest).toEqual(one.newest);
  });
});
