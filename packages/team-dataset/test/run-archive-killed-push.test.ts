// The push command itself is SIGKILLed in the middle of an upload, at every object it stores: the next push must go on by
// itself and leave the archive a push that was never killed leaves.
import { spawn } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, expect, it } from "vitest";
import { BUCKET, ENV_TOKEN } from "../../object-store/test/support.ts";
import { claimKey, indexesPrefix, openRun, sha256Of, watchPrefix } from "../src/run-archive.ts";
import { claimFile } from "../src/run-archive-claim.ts";
import { lockPush, readPushState } from "../src/run-archive-push.ts";
import { pullRun, runObjects } from "../src/run-archive-pull.ts";
import { directoryStore } from "./run-archive-killed-push.ts";
import { event, makeRun, put, removeDir, RUN_KEY, scratchDir, stopRecord, watchState } from "./run-archive-support.ts";

const COMMAND = fileURLToPath(new URL("./run-archive-killed-push.ts", import.meta.url));
let root: string;
beforeEach(() => void (root = scratchDir()));
afterEach(() => removeDir(root));

/** A stopped run with two generations: the push stores its claim, the stop twice, then a part and an index for each. */
function stopped(): string {
  const dir = makeRun(root, 2);
  writeFileSync(join(dir, "backend-events.jsonl"), event(1));
  put(`${dir}.watch`, "watch.json", watchState({ judged_generation: 1 }));
  put(`${dir}.watch`, "stop.json", stopRecord());
  return dir;
}

/** Push in another process; killed in the middle of storing object number `at`. Returns what it stored or tried to. */
async function push(bucket: string, dir: string, at: number): Promise<{ keys: string[]; end: number | string | null }> {
  const child = spawn(process.execPath, [COMMAND, bucket, dir, BUCKET, String(at)], { env: { PATH: process.env.PATH, ...ENV_TOKEN }, stdio: ["ignore", "pipe", "inherit"] });
  let said = "";
  child.stdout.on("data", (chunk: Buffer) => {
    said += chunk.toString();
    if (said.split("\n").length - 1 > at) child.kill("SIGKILL");
  });
  const end = await new Promise<number | string | null>((resolve) => child.once("close", (code, signal) => resolve(signal ?? code)));
  return { keys: said.split("\n").slice(0, -1), end };
}

/** Every object of the bucket by its hash; of a claim only that it is there, for each names another holder. */
async function contents(bucket: string): Promise<Record<string, string>> {
  const store = directoryStore(bucket);
  const keys = await runObjects(store, RUN_KEY);
  return Object.fromEntries(await Promise.all(keys.map(async (key) => [key, key === claimKey(RUN_KEY, 1) ? "" : sha256Of((await store.get(key)) as Uint8Array)])));
}

it("a push killed at any object goes on by itself, to the same archive", async () => {
  const dir = stopped();
  const whole = await push(join(root, "whole"), dir, Infinity);
  expect(whole.end).toBe(0);
  const wanted = await contents(join(root, "whole"));
  expect(whole.keys).toHaveLength(7);
  for (const [at, key] of whole.keys.entries()) {
    const bucket = join(root, `killed-${at}`);
    removeDir(`${dir}.push`);
    for (const name of [claimFile(dir), `${claimFile(dir)}.partial`]) removeDir(name);
    expect(await push(bucket, dir, at), key).toEqual({ keys: whole.keys.slice(0, at + 1), end: "SIGKILL" });
    expect(Object.keys(await contents(bucket)), key).toHaveLength(at); // what was in flight is not there
    // What is called confirmed is there, and nothing else is.
    const confirmed = readPushState(await openRun(dir))?.generations.length ?? 0;
    expect((await directoryStore(bucket).list(indexesPrefix(RUN_KEY))).length, key).toBe(confirmed);
    lockPush(dir)(); // the lock went with the process
    expect((await push(bucket, dir, Infinity)).end, key).toBe(0);
    expect(await contents(bucket), key).toEqual(wanted);
  }
  const store = directoryStore(join(root, "killed-4"));
  expect(await store.list(watchPrefix(RUN_KEY))).toHaveLength(1);
  const out = join(root, "home");
  await pullRun({ store, runKey: RUN_KEY, out, provenance: () => undefined, sheetConfig: () => "" });
  expect(readFileSync(join(out, "backend-events.jsonl"), "utf8")).toBe(event(1));
}, 120_000);
