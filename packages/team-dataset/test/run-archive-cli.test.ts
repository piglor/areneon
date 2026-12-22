import { rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { deleteIsDenied, type InMemoryObjectStore, ObjectStoreError, R2ObjectStore } from "@areneon/object-store";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { BUCKET, ENV_TOKEN, FakeR2, SECRETS } from "../../object-store/test/support.ts";
import { deleteProbeKey, indexKey, watchKey } from "../src/run-archive.ts";
import { type RunArchiveDeps, runArchiveCli } from "../src/run-archive-cli.ts";
import { lockPush } from "../src/run-archive-push.ts";
import { commit, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, tinyConfig, watchState } from "./run-archive-support.ts";

let root: string;
let store: InMemoryObjectStore;
let said: string[];
beforeEach(() => {
  root = scratchDir();
  store = newStore();
  said = [];
});
afterEach(() => removeDir(root));

const cli = (argv: string[], change: Partial<RunArchiveDeps> = {}): Promise<number> =>
  runArchiveCli(argv, {
    env: ENV_TOKEN,
    openStore: () => store,
    deleteIsDenied: () => Promise.resolve(true),
    provenance: () => undefined,
    sheetConfig: () => "",
    sleep: () => Promise.reject(new Error("no wait expected")),
    out: (line) => said.push(line),
    err: (line) => said.push(line),
    ...change,
  });
const args = (command: string, dir: string, ...more: string[]): string[] => [command, "--run-dir", dir, "--bucket", BUCKET, ...more];

describe("the results archive command", () => {
  it("pushes what is committed and says how far the bucket goes", async () => {
    expect(await cli(args("push", makeRun(root, 2)))).toBe(0);
    expect(said).toEqual(["run-archive: generation 0 is in the bucket", "run-archive: generation 1 is in the bucket", `{"run_key":"${RUN_KEY}","confirmed_generation":1}`]);
  });

  it("follows a run to its last generation, through a store failure", async () => {
    const dir = makeRun(root, 1);
    let rounds = 0;
    const flaky = Object.assign(Object.create(store) as InMemoryObjectStore, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: (key: string, body: Uint8Array) => (rounds === 0 ? Promise.reject(new ObjectStoreError("unavailable")) : store.putIfAbsent(key, body)),
    });
    const sleep = (): Promise<void> => {
      rounds += 1;
      if (rounds === 2) commit(dir, 1);
      return Promise.resolve();
    };
    expect(await cli(args("push", dir, "--follow", "--until-generation", "1"), { openStore: () => flaky, sleep })).toBe(0);
    expect(rounds).toBe(2);
    expect(said[0]).toBe("run-archive: store: unavailable: object store refused: the store could not be reached or is busy");
    expect(said.at(-1)).toContain('"confirmed_generation":1');
  });

  it("stops following when the watchdog has stopped the run and everything is in the bucket", async () => {
    const dir = makeRun(root, 2);
    const state = { calibrated: false, judged_generation: 1, limits_hash: "b".repeat(64), metrics_missed: 0, plateau: { done: 0, missed: 0, results: [] }, used_seconds: 60 };
    put(`${dir}.watch`, "watch.json", JSON.stringify(state));
    put(`${dir}.watch`, "stop.json", JSON.stringify({ cause: "forfeits", generation: 1, committed_generations: 1, used_seconds: 60 }));
    expect(await cli(args("push", dir, "--follow", "--until-generation", "50"))).toBe(0);
    expect(said.at(-1)).toContain('"confirmed_generation":1');
    const record = JSON.parse(Buffer.from((await store.get(watchKey(RUN_KEY, 0))) as Uint8Array).toString()) as { stop: object };
    expect(record.stop).toEqual({ cause: "forfeits", generation: 1, committed_generations: 1, used_seconds: 60 });
  });

  it("tries again while the run's records are being changed", async () => {
    const dir = makeRun(root, 1);
    put(dir, "native/.own-model-check-next.json", "{}");
    const sleep = (): Promise<void> => Promise.resolve(rmSync(join(dir, "native/.own-model-check-next.json")));
    expect(await cli(args("push", dir, "--follow", "--until-generation", "0"), { sleep })).toBe(0);
    expect(said[0]).toContain("run_busy");
  });

  it("refuses a second push, and a run config that names somebody, before anything is stored", async () => {
    const dir = makeRun(root, 1);
    const unlock = lockPush(dir);
    expect(await cli(args("push", dir))).toBe(1);
    expect(said.at(-1)).toContain("push_running");
    unlock();
    // The first of two equal keys: no parser shows it, but it would be in the bucket.
    writeFileSync(join(dir, "run-config.json"), JSON.stringify(tinyConfig()).replace("{", '{"lineage_id":"/home/ada",'));
    for (const command of ["check", "push"]) {
      expect(await cli(args(command, dir))).toBe(1);
      expect(said.at(-1)).toContain("record_personal");
    }
    expect(store.writes).toEqual([]);
  });

  it("ends following on a refusal", async () => {
    const dir = makeRun(root, 1);
    writeFileSync(join(dir, "generations/g000000/episodes/a.json"), "changed");
    expect(await cli(args("push", dir, "--follow", "--until-generation", "1"))).toBe(1);
    expect(said).toEqual([expect.stringContaining("generation_changed")]);
  });

  it("refuses a credential that may delete before anything is written, and says so in a check", async () => {
    const dir = makeRun(root, 1);
    const asked: string[] = [];
    const allowed = { deleteIsDenied: (_: unknown, key: string) => (asked.push(key), Promise.resolve(false)) };
    expect(await cli(args("push", dir), allowed)).toBe(1);
    expect(await cli(args("check", dir), allowed)).toBe(1);
    expect(store.writes).toEqual([]);
    expect(asked).toEqual([deleteProbeKey(RUN_KEY), deleteProbeKey(RUN_KEY)]);
    expect(said.every((line) => line.includes("delete_allowed"))).toBe(true);
    said = [];
    expect(await cli(args("check", dir))).toBe(0);
    expect(said).toEqual([`{"run_key":"${RUN_KEY}","generations":0,"delete_denied":true}`]);
  });

  it.each([
    [["delete"]],
    [["pull", "--bucket", BUCKET]],
    [["pull", "--bucket", BUCKET, "--run-key", "x", "--out", "y", "--force"]],
    [["push", "--bucket", BUCKET]],
    [["push", "--run-dir", "x"]],
    [["push", "--run-dir", "x", "--bucket", BUCKET, "--force"]],
    [["push", "--run-dir", "x", "--bucket", BUCKET, "--follow"]],
    [["push", "--run-dir", "x", "--bucket", BUCKET, "--follow", "--until-generation", "-1"]],
    [["push", "--run-dir", "x", "--bucket", BUCKET, "--secret-access-key", "y"]],
  ])("a bad command line is a usage error: %j", async (argv) => {
    expect(await cli(argv)).toBe(2);
    expect(said).toHaveLength(1);
  });

  it("pulls a run with a credential that may only read, and checks it with the given Python", async () => {
    const dir = makeRun(root, 2);
    put(`${dir}.watch`, "watch.json", watchState());
    expect(await cli(args("push", dir))).toBe(0);
    said = [];
    const checked: string[] = [];
    const deps = { deleteIsDenied: () => Promise.reject(new Error("not asked")), provenance: (python: string) => void checked.push(python) };
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", join(root, "back"), "--bucket", BUCKET, "--python", "py"], deps)).toBe(0);
    expect(checked).toEqual(["py"]);
    expect(said.at(-1)).toMatch(new RegExp(`^{"run_key":"${RUN_KEY}","generations":2,"objects":[0-9]+}$`));
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", join(root, "back"), "--bucket", BUCKET], deps)).toBe(1);
    expect(said.at(-1)).toContain("output_exists");
    const again = (...more: string[]): Promise<number> => cli(["pull", "--run-key", RUN_KEY, "--out", join(root, more.join("")), "--bucket", BUCKET, ...more], deps);
    expect(await again("--to-generation", "0", "--read-only")).toBe(0);
    expect(said.at(-1)).toContain('"generations":1');
    expect(await again("--to-generation", "x")).toBe(2);
  });

  it("reports what it does not expect in fixed words", async () => {
    expect(await cli(args("push", makeRun(root, 1)), { openStore: () => { throw new Error("secret detail"); } })).toBe(1);
    expect(said).toEqual(["run-archive: failed"]);
  });

  it("never prints a credential, the bucket or the account, whatever the store answers", async () => {
    const dir = makeRun(root, 1);
    const r2 = new FakeR2();
    const wired: Partial<RunArchiveDeps> = {
      openStore: (settings, layout) => new R2ObjectStore(settings, layout, { fetch: r2.fetch }),
      deleteIsDenied: (settings, key) => deleteIsDenied(settings, key, { fetch: r2.fetch }),
    };
    r2.override = (request) => (request.method === "DELETE" ? new Response(SECRETS.join(" "), { status: 403 }) : undefined);
    expect(await cli(args("push", dir), wired)).toBe(0);
    expect(r2.objects.has(indexKey(RUN_KEY, 0))).toBe(true);
    for (const status of [401, 403, 500, 418]) {
      r2.override = () => new Response(SECRETS.join(" "), { status });
      expect(await cli(args("push", dir), wired)).toBe(1);
    }
    for (const secret of SECRETS) expect(said.join("\n")).not.toContain(secret);
  });
});
