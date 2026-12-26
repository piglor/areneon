// A push that begins late, after a new machine or an outage, finds several generations it has nothing of. Whenever the
// machine is lost then, a new one must be able to go on with the run from what the bucket holds.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { InMemoryObjectStore, type ObjectStore } from "@areneon/object-store";
import { afterEach, beforeEach, expect, it } from "vitest";
import { indexesPrefix, openRun, RunArchiveError, runArchiveLayout } from "../src/run-archive.ts";
import { pullRun } from "../src/run-archive-pull.ts";
import { pushCommitted } from "../src/run-archive-push.ts";
import { loopRecordsDir } from "../src/run-archive-records.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { event, makeRun, put, removeDir, RUN_KEY, scratchDir, watchState } from "./run-archive-support.ts";

let root: string;
beforeEach(() => void (root = scratchDir()));
afterEach(() => removeDir(root));

const LOG = "backend-events.jsonl";
const LOST = "the machine is lost";

/** Push a run of three generations; the machine is lost before it stores object number `at`. Returns whether it was. */
async function pushUntil(bucket: InMemoryObjectStore, dir: string, at: number): Promise<boolean> {
  let puts = 0;
  const store: ObjectStore = {
    putIfAbsent: (key, body) => (puts++ < at ? bucket.putIfAbsent(key, body) : Promise.reject(new Error(LOST))),
    get: (key) => bucket.get(key),
    head: (key) => bucket.head(key),
    list: (prefix) => bucket.list(prefix),
    overwriteCurrent: (body) => bucket.overwriteCurrent(body),
  };
  try {
    const run = await openRun(dir);
    const watch = await WatchLog.open(store, run);
    await watch.push();
    await pushCommitted(store, run, { watch: watch.newest?.sequence ?? null });
    return false;
  } catch (error) {
    if ((error as Error).message !== LOST) throw error;
    return true;
  }
}

it("a late push never leaves a bucket from which the run cannot go on", async () => {
  const stuck: string[] = [];
  let at = 0;
  for (let lost = true; lost; at += 1) {
    const machine = join(root, `machine-${at}`);
    const dir = makeRun(machine, 3);
    put(dir, LOG, event(1) + event(2));
    // As `--keep-records` leaves it: a copy of every generation but the newest.
    put(loopRecordsDir(dir), `g000000/${LOG}`, "");
    put(loopRecordsDir(dir), `g000001/${LOG}`, event(1));
    put(`${dir}.watch`, "watch.json", watchState({ judged_generation: 2 }));
    const bucket = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
    lost = await pushUntil(bucket, dir, at);
    const stored = (await bucket.list(indexesPrefix(RUN_KEY))).length;
    if (!lost) expect(readdirSync(loopRecordsDir(dir))).toEqual([]); // all are in the bucket
    if (stored === 0) continue; // a new machine starts from the beginning
    try {
      await pullRun({ store: bucket, runKey: RUN_KEY, out: join(root, `new-${at}`), provenance: () => undefined, sheetConfig: () => "" });
      expect(readFileSync(join(root, `new-${at}`, LOG), "utf8")).toBe(["", event(1), event(1) + event(2)][stored - 1]);
    } catch (error) {
      if (!(error instanceof RunArchiveError)) throw error;
      stuck.push(`lost at object ${at}, ${stored} generations stored: ${error.code}`);
    }
  }
  expect(at).toBeGreaterThan(6);
  expect(stuck).toEqual([]);
});
