import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type InMemoryObjectStore, ObjectStoreError } from "@areneon/object-store";
import { readRunClaim } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type ArchivedRun, claimKey, openRun } from "../src/run-archive.ts";
import { claimFile, holdClaim, takeClaim } from "../src/run-archive-claim.ts";
import { pushCommitted } from "../src/run-archive-push.ts";
import { makeRun, newStore, removeDir, RUN_KEY, scratchDir } from "./run-archive-support.ts";

let root: string;
let store: InMemoryObjectStore;
let run: ArchivedRun;
beforeEach(async () => {
  root = scratchDir();
  store = newStore();
  run = await openRun(makeRun(root, 2));
});
afterEach(() => removeDir(root));

const over = (change: Partial<InMemoryObjectStore>): InMemoryObjectStore =>
  Object.assign(Object.create(store) as InMemoryObjectStore, { list: (p: string) => store.list(p), get: (k: string) => store.get(k), putIfAbsent: (k: string, b: Uint8Array) => store.putIfAbsent(k, b), ...change });
const code = (name: string): object => expect.objectContaining({ code: name }) as object;

describe("the claim on a run", () => {
  it("is numbered from 1, kept beside the run, and names the newest archived generation", async () => {
    const first = await takeClaim(store, run);
    expect([first.claim, first.from_generation]).toEqual([1, undefined]);
    expect(await takeClaim(store, run)).toEqual(first);
    await pushCommitted(store, run);
    const second = await takeClaim(store, run, join(root, "other"));
    expect([second.claim, second.from_generation]).toEqual([2, 1]);
    expect(second.holder).not.toBe(first.holder);
    expect(readRunClaim(JSON.parse(readFileSync(claimFile(join(root, "other")), "utf8")))).toEqual(second);
    await expect(holdClaim(store, run, first)).rejects.toEqual(code("superseded"));
    await expect(takeClaim(store, run)).rejects.toEqual(code("superseded"));
    await holdClaim(store, run, second);
  });

  it("takes the next number when another machine was faster, and knows its own write when the answer was lost", async () => {
    let raced = false;
    const faster = over({
      putIfAbsent: async (key, body) => {
        if (!raced) {
          raced = true;
          await takeClaim(store, run, join(root, "faster"));
        }
        await store.putIfAbsent(key, body);
      },
    });
    expect((await takeClaim(faster, run, join(root, "slower"))).claim).toBe(2);
    const lost = over({ putIfAbsent: (key, body) => store.putIfAbsent(key, body).then(() => Promise.reject(new ObjectStoreError("exists"))) });
    expect((await takeClaim(lost, run, join(root, "lost"))).claim).toBe(3);
  });

  it("claims for a run whose directory's parent is not there yet, and stores no claim it could not keep", async () => {
    const fresh = join(root, "new-machine/runs/a-run");
    expect((await takeClaim(store, run, fresh)).claim).toBe(1);
    expect(existsSync(claimFile(fresh))).toBe(true);
    writeFileSync(join(root, "a-file"), "");
    await expect(takeClaim(store, run, join(root, "a-file/a-run"))).rejects.toThrow();
    expect(store.keys()).toEqual([claimKey(RUN_KEY, 1)]);
  });

  it("takes a run over only when told to: a copy without a claim does not end the machine that has the run", async () => {
    const other = await takeClaim(store, run, join(root, "other"));
    await expect(takeClaim(store, run)).rejects.toEqual(code("not_claimed"));
    await holdClaim(store, run, other);
    expect((await takeClaim(store, run, run.dir)).claim).toBe(2);
  });

  it("knows its claim again when it was stored but could not be read back", async () => {
    await expect(takeClaim(over({ get: () => Promise.reject(new ObjectStoreError("unavailable")) }), run)).rejects.toEqual(code("unavailable"));
    expect(existsSync(claimFile(run.dir))).toBe(false);
    expect((await takeClaim(store, run)).claim).toBe(1);
    expect(existsSync(claimFile(run.dir))).toBe(true);
    expect(store.keys()).toEqual([claimKey(RUN_KEY, 1)]);
  });

  it("leaves no claim beside the run when the bucket cannot be reached or does not keep it", async () => {
    await expect(takeClaim(over({ putIfAbsent: () => Promise.reject(new ObjectStoreError("unavailable")) }), run)).rejects.toEqual(code("unavailable"));
    await expect(takeClaim(over({ putIfAbsent: () => Promise.resolve() }), run)).rejects.toEqual(code("claim_invalid"));
    expect(existsSync(claimFile(run.dir))).toBe(false);
  });

  it("refuses claims it cannot trust: unreadable, of another config, with a gap, or gone", async () => {
    const own = await takeClaim(store, run);
    await expect(holdClaim(newStore(), run, own)).rejects.toEqual(code("claim_invalid"));
    await expect(takeClaim(store, { ...run, configHash: "f".repeat(64) }, join(root, "other"))).rejects.toEqual(code("claim_invalid"));
    writeFileSync(claimFile(run.dir), "{");
    await expect(takeClaim(store, run)).rejects.toEqual(code("claim_invalid"));
    rmSync(claimFile(run.dir));
    const gap = newStore();
    await gap.putIfAbsent(claimKey(RUN_KEY, 2), (await store.get(claimKey(RUN_KEY, 1))) as Uint8Array);
    await expect(takeClaim(gap, run)).rejects.toEqual(code("claim_invalid"));
    const renumbered = newStore();
    await renumbered.putIfAbsent(claimKey(RUN_KEY, 1), Buffer.from(Buffer.from((await store.get(claimKey(RUN_KEY, 1))) as Uint8Array).toString().replace('"claim":1', '"claim":2')));
    await expect(takeClaim(renumbered, run)).rejects.toEqual(code("claim_invalid"));
    await expect(takeClaim(over({ get: () => Promise.resolve(null) }), run)).rejects.toEqual(code("claim_invalid"));
  });
});
