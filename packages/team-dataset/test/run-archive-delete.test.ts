import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { InMemoryObjectStore, ObjectStoreError } from "@areneon/object-store";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { BUCKET, ENV, SECRETS } from "../../object-store/test/support.ts";
import { evaluationKey, indexKey, openRun, partKey, runArchiveLayout, stopKey, watchKey } from "../src/run-archive.ts";
import { runArchiveDeleteCli, type RunDeleteDeps } from "../src/run-archive-delete.ts";
import { pushEvaluation } from "../src/run-archive-evaluation.ts";
import { olderRecordsDir, type PullInput, pullRun, receiptFile } from "../src/run-archive-pull.ts";
import { pushCommitted } from "../src/run-archive-push.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { noteWithoutGames } from "../src/run-archive-without-games.ts";
import { commit, evaluate, event, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, stopRecord, watchState } from "./run-archive-support.ts";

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
  put(`${dir}.watch`, "watch.json", watchState());
  put(`${dir}.watch`, "stop.json", stopRecord());
  const run = await openRun(dir);
  const watch = await WatchLog.open(store, run);
  await watch.push();
  // Each generation is pushed while it is the newest, with a native record and a log of its own time.
  removeDir(join(dir, "generations/g000001"));
  for (const g of [0, 1]) {
    if (g === 1) commit(dir, 1);
    put(dir, "native/own-model-check.json", `{"checked":${g}}`);
    writeFileSync(join(dir, "backend-events.jsonl"), [event(0), event(1)].slice(0, g + 1).join(""));
    await pushCommitted(store, run, { segmentBytes: 1000, watch: 0 });
  }
  evaluate(dir, "progress", 1);
  await pushEvaluation(store, run, "progress", [], 1000);
  await pull();
});
afterEach(() => removeDir(root));

const pull = (change: Partial<PullInput> = {}) => pullRun({ store, runKey: RUN_KEY, out: home, provenance: () => undefined, sheetConfig: () => "", ...change });
const pullAgain = async (change: Partial<PullInput>): Promise<void> => {
  for (const name of ["", ".pull", ".push", ".watch", ".progress", ".progress.looks.jsonl"]) removeDir(home + name);
  await pull(change);
};
/** The dry run and the delete both refuse for just these reasons, and nothing goes. */
async function refuses(...objections: object[]): Promise<void> {
  said = [];
  expect(await cli()).toBe(1);
  expect((JSON.parse(said[0] as string) as { refusals: object[] }).refusals).toEqual(objections);
  expect(said.at(-1)).toContain("a delete would be refused");
  expect(await cli(["--delete"])).toBe(1);
  expect(gone).toEqual([]);
  expect(existsSync(`${home}.pull/deleting.json`)).toBe(false);
}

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
    const parts = store.keys().filter((key) => key.includes("/parts/")).length;
    expect(said).toEqual([`{"run_key":"${RUN_KEY}","would_delete":{"parts":${parts},"indexes":2,"evaluations":1,"stops":1,"claims":0,"watch":1},"generations":{"first":0,"last":1},"refusals":[]}`, "run-archive-delete: nothing was deleted; give --delete to delete"]);
  });

  it("does not delete games on the strength of a copy that lacks them", async () => {
    const other = join(root, "other");
    mkdirSync(other);
    const dir = makeRun(other, 2);
    noteWithoutGames(dir);
    store = newStore();
    put(`${dir}.watch`, "watch.json", watchState());
    const run = await openRun(dir);
    await (await WatchLog.open(store, run)).push();
    await pushCommitted(store, run, { segmentBytes: 1000, watch: 0 });
    await pullAgain({});
    said = [];
    expect(await cli(["--delete"])).toBe(1);
    expect(said.join("\n")).toContain("copy_changed");
    expect(gone).toEqual([]);
  });

  it("leaves the pulled run as it is", async () => {
    const tree = (): string[] => ["", ".pull", ".push", ".watch"].flatMap((suffix) => (readdirSync(home + suffix, { recursive: true }) as string[]).map((path) => suffix + path)).sort();
    const before = tree();
    expect(await cli()).toBe(0);
    expect(tree()).toEqual(before);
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

  it("goes on without parts only after a delete that began from this pull, and with the hours and the stop still here", async () => {
    const parts = store.keys().filter((key) => key.includes("/parts/"));
    gone.push(...parts); // somebody else took them
    const refusals = async (): Promise<object[]> => ((said = []), await cli(), (JSON.parse(said[0] as string) as { refusals: object[] }).refusals);
    expect(await refusals()).toEqual([{ code: "parts_gone" }]);
    gone = [];
    let calls = 0;
    const failing = { remove: (key: string) => (calls++ < parts.length + 4 ? Promise.resolve(gone.push(key) > 0) : Promise.reject(new ObjectStoreError("unavailable"))) };
    expect(await cli(["--delete"], { openRemover: () => failing })).toBe(1);
    expect(store.keys().filter((key) => !gone.includes(key))).toEqual([watchKey(RUN_KEY, 0)]); // its copy is gone, so the set in the bucket is broken
    expect(await refusals()).toEqual([]);
    const stop = readFileSync(`${home}.watch/stop.json`);
    rmSync(`${home}.watch/stop.json`);
    expect(await refusals()).toEqual([{ code: "watch_changed" }]);
    writeFileSync(`${home}.watch/stop.json`, stop);
    const receipt = readFileSync(receiptFile(home), "utf8");
    writeFileSync(receiptFile(home), `${receipt} `); // another pull's receipt
    expect(await refusals()).toEqual([{ code: "parts_gone" }]);
    writeFileSync(receiptFile(home), receipt);
    expect(await cli(["--delete"])).toBe(0);
    expect([...gone].sort()).toEqual(store.keys());
  });

  it("refuses without the receipt of a pull of this run", async () => {
    writeFileSync(receiptFile(home), '{"format":"run-pull/1","run_key":"another"}');
    await refuses({ code: "receipt_missing" });
    rmSync(receiptFile(home));
    await refuses({ code: "receipt_missing" });
  });

  it("refuses after a pull with --read-only: the stop and the hours are only in the bucket", async () => {
    await pullAgain({ readOnly: true });
    await refuses({ code: "copy_read_only" }, { code: "watch_changed" });
    // Also with a receipt that does not say how the pull was made.
    const { read_only: _, slim: __, ...older } = JSON.parse(readFileSync(receiptFile(home), "utf8")) as Record<string, unknown>;
    writeFileSync(receiptFile(home), JSON.stringify(older));
    await refuses({ code: "copy_slim" }, { code: "copy_read_only" }, { code: "watch_changed" });
  });

  it("refuses after a pull to go on", async () => {
    await pullAgain({ toGoOn: true });
    await refuses({ code: "copy_to_go_on" }, { code: "copy_changed", generation: 0 });
  });

  it("refuses after a slim pull, whatever its receipt says", async () => {
    await pullAgain({ slim: true });
    const lost = [0, 1].map((generation) => ({ code: "copy_changed", generation }));
    await refuses({ code: "copy_slim" }, { code: "copy_read_only" }, ...lost, { code: "watch_changed" });
    const receipt = JSON.parse(readFileSync(receiptFile(home), "utf8")) as object;
    writeFileSync(receiptFile(home), JSON.stringify({ ...receipt, slim: false, read_only: false }));
    await refuses(...lost, { code: "watch_changed" });
  });

  it.each([
    ["the hours are other ones", (dir: string) => put(dir, "watch.json", watchState({ used_seconds: 59 }))],
    ["the stop is another one", (dir: string) => put(dir, "stop.json", stopRecord({ cause: "disk" }))],
    ["the stop is gone", (dir: string) => rmSync(join(dir, "stop.json"))],
    ["the stop was accepted since", (dir: string) => renameSync(join(dir, "stop.json"), join(dir, "accepted-stop-1.json"))],
    ["the state is gone", (dir: string) => removeDir(dir)],
    ["the state is a made-up one", (dir: string) => put(dir, "watch.json", "{}")],
  ])("refuses when %s", async (_, change) => {
    change(`${home}.watch`);
    await refuses({ code: "watch_changed" });
  });

  it("refuses when the results of an evaluation are not all at home, or not readable in the bucket", async () => {
    const looks = `${home}.progress.looks.jsonl`;
    const log = readFileSync(looks);
    writeFileSync(looks, "");
    await refuses({ code: "evaluation_changed" });
    writeFileSync(looks, Buffer.concat([log, log])); // looked at again at home
    expect(await cli()).toBe(0);
    rmSync(`${home}.progress/g000001/progress.json`);
    await refuses({ code: "evaluation_changed" });
    store.seed(evaluationKey(RUN_KEY, "progress", 0), new Uint8Array([1]));
    await refuses({ code: "evaluation_changed" });
  });

  it("refuses when the watch records in the bucket do not hold together", async () => {
    store.seed(watchKey(RUN_KEY, 0), new Uint8Array([1]));
    await refuses({ code: "watch_changed" });
  });

  it("refuses when the event log or a native record is not what the archive holds", async () => {
    const log = join(home, "backend-events.jsonl");
    for (const change of [event(0), event(1) + event(0), ""]) {
      writeFileSync(log, change);
      await refuses(...(change === event(0) ? [1] : [0, 1]).map((generation) => ({ code: "records_changed", generation })));
    }
    rmSync(log);
    await refuses({ code: "records_changed", generation: 0 }, { code: "records_changed", generation: 1 });
    writeFileSync(log, event(0) + event(1) + event(2)); // the log only grows
    const record = put(home, "native/own-model-check.json", '{"checked":2}');
    expect(record).toHaveLength(64);
    await refuses({ code: "records_changed", generation: 1 });
    put(home, "native/own-model-check.json", '{"checked":1}');
    const older = olderRecordsDir(home, 0);
    expect(readFileSync(join(older, "native/own-model-check.json"), "utf8")).toBe('{"checked":0}');
    removeDir(older); // the only copy of the record as generation 0 had it
    await refuses({ code: "records_changed", generation: 0 });
    put(older, "native/own-model-check.json", '{"checked":0}');
    expect(await cli(["--delete"])).toBe(0);
  });

  it("refuses after a pull of a part of the run", async () => {
    await pullAgain({ toGeneration: 0 });
    await refuses({ code: "copy_partial" });
  });

  it("refuses when the bucket holds an object the receipt does not name", async () => {
    store.seed(partKey(RUN_KEY, "f".repeat(64)), new Uint8Array([1]));
    await refuses({ code: "listing_changed" });
  });

  it("refuses when an index is another one or is gone", async () => {
    const other = newStore();
    const dir = makeRun(join(root, "other"), 0);
    commit(dir, 0, { metrics: false });
    commit(dir, 1);
    await pushCommitted(other, await openRun(dir));
    store.seed(indexKey(RUN_KEY, 0), (await other.get(indexKey(RUN_KEY, 0))) as Uint8Array);
    await refuses({ code: "index_changed", generation: 0 });
    gone.push(indexKey(RUN_KEY, 0));
    expect(await cli()).toBe(1);
    expect(said.join("\n")).toContain("index_changed: generation 0: an index in the bucket is not the one the receipt names");
  });

  it("refuses when the local copy has lost or changed a file since the pull", async () => {
    put(home, "metrics/g000000.json", "{}");
    await refuses({ code: "copy_changed", generation: 0 });
    rmSync(join(home, "generations/g000001/stream.jsonl"));
    await refuses({ code: "copy_changed", generation: 0 }, { code: "copy_changed", generation: 1 });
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
