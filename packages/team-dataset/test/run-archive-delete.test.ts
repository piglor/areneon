import { rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { InMemoryObjectStore, ObjectStoreError } from "@areneon/object-store";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { BUCKET, ENV, SECRETS } from "../../object-store/test/support.ts";
import { indexKey, openRun, partKey, runArchiveLayout, stopKey, watchKey } from "../src/run-archive.ts";
import { runArchiveDeleteCli, type RunDeleteDeps } from "../src/run-archive-delete.ts";
import { pullRun, receiptFile } from "../src/run-archive-pull.ts";
import { pushCommitted } from "../src/run-archive-push.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { commit, event, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, stopRecord, watchState } from "./run-archive-support.ts";

let root: string;
let home: string;
let store: InMemoryObjectStore;
let gone: string[];
let said: string[];
beforeEach(async () => {
  root = scratchDir();
  home = join(root, "home");
  store = newStore();
  gone = [];
  said = [];
  const dir = makeRun(root, 2);
  writeFileSync(join(dir, "backend-events.jsonl"), event(0));
  put(`${dir}.watch`, "watch.json", watchState());
  put(`${dir}.watch`, "stop.json", stopRecord());
  const run = await openRun(dir);
  const watch = await WatchLog.open(store, run);
  await watch.push();
  await pushCommitted(store, run, { segmentBytes: 1000, watch: 0 });
  await pull();
});
afterEach(() => removeDir(root));

const pull = (toGeneration?: number) => pullRun({ store, runKey: RUN_KEY, out: home, provenance: () => undefined, sheetConfig: () => "", ...(toGeneration === undefined ? {} : { toGeneration, readOnly: true }) });

/** The store without what was removed. */
const left = async (): Promise<InMemoryObjectStore> => {
  const copy = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
  for (const key of store.keys()) if (!gone.includes(key)) copy.seed(key, (await store.get(key)) as Uint8Array);
  return copy;
};
const cli = async (more: string[] = [], change: Partial<RunDeleteDeps> = {}): Promise<number> => {
  const now = await left();
  return runArchiveDeleteCli(["--run-dir", home, "--bucket", BUCKET, ...more], {
    env: ENV,
    openStore: () => now,
    openRemover: () => ({ remove: (key) => Promise.resolve(gone.push(key) > 0) }),
    out: (line) => said.push(line),
    err: (line) => said.push(line),
    ...change,
  });
};

describe("deleting a run's results", () => {
  it("deletes nothing without --delete and says what it would do", async () => {
    expect(await cli()).toBe(0);
    expect(gone).toEqual([]);
    expect(said).toEqual([`{"run_key":"${RUN_KEY}","would_delete":${store.keys().length}}`, "run-archive-delete: nothing was deleted; give --delete to delete"]);
  });

  it("deletes every object the receipt names, the indexes last", async () => {
    expect(await cli(["--delete"])).toBe(0);
    expect([...gone].sort()).toEqual(store.keys());
    expect(gone.slice(-4)).toEqual([indexKey(RUN_KEY, 0), indexKey(RUN_KEY, 1), stopKey(RUN_KEY, 0), watchKey(RUN_KEY, 0)]);
    expect(said).toEqual([`{"run_key":"${RUN_KEY}","deleted":${gone.length},"kept":0}`]);
    expect(await cli(["--delete"])).toBe(0); // nothing is left to do
    expect(said.at(-1)).toContain('"deleted":0');
  });

  it.each(["among the parts", "after the parts"])("goes on after an interruption %s", async (where) => {
    let calls = 0;
    const until = where === "among the parts" ? 2 : store.keys().length - 2;
    const failing = { remove: (key: string) => (calls++ < until ? Promise.resolve(gone.push(key) > 0) : Promise.reject(new ObjectStoreError("unavailable"))) };
    expect(await cli(["--delete"], { openRemover: () => failing })).toBe(1);
    expect(gone).toHaveLength(until);
    expect(await cli(["--delete"])).toBe(0);
    expect([...gone].sort()).toEqual(store.keys());
  });

  it("counts what a bucket lock keeps, and leaves the indexes with it", async () => {
    const asked: string[] = [];
    expect(await cli(["--delete"], { openRemover: () => ({ remove: (key) => (asked.push(key), Promise.resolve(false)) }) })).toBe(0);
    expect(said).toEqual([`{"run_key":"${RUN_KEY}","deleted":0,"kept":${store.keys().length}}`]);
    expect(asked.every((key) => key.includes("/parts/"))).toBe(true);
  });

  it("refuses without the receipt of a pull of this run", async () => {
    writeFileSync(receiptFile(home), '{"format":"run-pull/1","run_key":"another"}');
    expect(await cli(["--delete"])).toBe(1);
    rmSync(receiptFile(home));
    expect(await cli(["--delete"])).toBe(1);
    expect(said).toEqual([expect.stringContaining("no receipt"), expect.stringContaining("no receipt")]);
    expect(gone).toEqual([]);
  });

  it("refuses after a pull of a part of the run", async () => {
    for (const name of ["", ".pull", ".push", ".watch"]) removeDir(home + name);
    await pull(0);
    expect(await cli(["--delete"])).toBe(1);
    expect(said[0]).toContain("a part of the run only");
    expect(gone).toEqual([]);
  });

  it("refuses when the bucket holds an object the receipt does not name", async () => {
    store.seed(partKey(RUN_KEY, "f".repeat(64)), new Uint8Array([1]));
    expect(await cli(["--delete"])).toBe(1);
    expect(said[0]).toContain("does not name");
    expect(gone).toEqual([]);
  });

  it("refuses when an index is another one or is gone", async () => {
    const other = newStore();
    const dir = makeRun(join(root, "other"), 0);
    commit(dir, 0, { metrics: false });
    commit(dir, 1);
    await pushCommitted(other, await openRun(dir));
    store.seed(indexKey(RUN_KEY, 0), (await other.get(indexKey(RUN_KEY, 0))) as Uint8Array);
    expect(await cli(["--delete"])).toBe(1);
    gone.push(indexKey(RUN_KEY, 0));
    expect(await cli(["--delete"])).toBe(1);
    expect(said).toEqual([expect.stringContaining("not the one the receipt names"), expect.stringContaining("not the one the receipt names")]);
  });

  it("refuses when the local copy has lost or changed a file since the pull", async () => {
    put(home, "metrics/g000000.json", "{}");
    expect(await cli(["--delete"])).toBe(1);
    rmSync(join(home, "generations/g000000/stream.jsonl"));
    expect(await cli(["--delete"])).toBe(1);
    expect(said).toEqual([expect.stringContaining("no longer has every file"), expect.stringContaining("no longer has every file")]);
    expect(gone).toEqual([]);
  });

  it("refuses a directory that is not a run, a bad command line and a credential on it", async () => {
    expect(await cli([], { openStore: () => { throw new Error("secret detail"); } })).toBe(1);
    expect(await cli(["--force"])).toBe(2);
    expect(await cli(["--token", "x"])).toBe(2);
    expect(await runArchiveDeleteCli(["--bucket", BUCKET], { env: ENV, out: () => undefined, err: (line: string) => said.push(line) } as unknown as RunDeleteDeps)).toBe(2);
    rmSync(join(home, "run-config.json"));
    expect(await cli()).toBe(1);
    expect(said[0]).toBe("run-archive-delete: failed");
    for (const secret of SECRETS) expect(said.join("\n")).not.toContain(secret);
  });
});
