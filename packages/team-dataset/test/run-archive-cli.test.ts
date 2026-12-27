import { existsSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { deleteIsDenied, type InMemoryObjectStore, ObjectStoreError, R2ObjectStore } from "@areneon/object-store";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { BUCKET, ENV_TOKEN, FakeR2, SECRETS } from "../../object-store/test/support.ts";
import { claimKey, deleteProbeKey, evaluationKey, indexKey, openRun, stopsPrefix, watchKey, watchPrefix } from "../src/run-archive.ts";
import { takeClaim } from "../src/run-archive-claim.ts";
import { type RunArchiveDeps, runArchiveCli } from "../src/run-archive-cli.ts";
import { lockFile, lockPush, pushHeartbeatFile } from "../src/run-archive-push.ts";
import { chooseWithoutGames, isWithoutGames } from "../src/run-archive-without-games.ts";
import { commit, evaluate, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, stopRecord, tinyConfig, watchState } from "./run-archive-support.ts";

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
    alive: () => false,
    syntheticTeams: () => { throw new Error("not asked"); },
    syntheticDataset: () => { throw new Error("not asked"); },
    sleep: () => Promise.reject(new Error("no wait expected")),
    out: (line) => said.push(line),
    err: (line) => said.push(line),
    ...change,
  });
const args = (command: string, dir: string, ...more: string[]): string[] => [command, "--run-dir", dir, "--bucket", BUCKET, ...more];

describe("the results archive command", () => {
  it("ends the push of a machine that was replaced, before it stores anything more", async () => {
    const dir = makeRun(root, 1);
    expect(await cli(args("push", dir))).toBe(0);
    const inputs = join(root, "inputs");
    put(inputs, "run-config.json", JSON.stringify(tinyConfig()));
    const claim = ["claim", "--run-dir", inputs, "--for", join(root, "elsewhere"), "--bucket", BUCKET];
    expect(await cli(claim)).toBe(0);
    expect(await cli(claim)).toBe(0); // again on the same machine: the claim it has
    expect(said.slice(-2)).toEqual([`{"run_key":"${RUN_KEY}","claim":2}`, `{"run_key":"${RUN_KEY}","claim":2}`]);
    const held = store.keys();
    commit(dir, 1);
    put(`${dir}.watch`, "watch.json", watchState({ used_seconds: 7200 }));
    expect(await cli(args("push", dir, "--follow", "--until-generation", "5"))).toBe(3);
    expect(said.at(-1)).toContain("superseded: run archive refused: another machine went on with this run");
    expect(await cli(args("push", dir))).toBe(3);
    expect(await cli(args("release", dir, "--anyway"))).toBe(3);
    expect(store.keys()).toEqual(held);
    expect((JSON.parse(readFileSync(pushHeartbeatFile(dir), "utf8")) as { failing: string }).failing).toBe("superseded");
    expect(await cli(["claim", "--run-dir", inputs, "--bucket", BUCKET])).toBe(2);
  });

  it("still says what would be lost when the bucket takes no claim either", async () => {
    const dir = makeRun(root, 1);
    const denied = Object.assign(Object.create(store) as InMemoryObjectStore, { list: (prefix: string) => store.list(prefix), putIfAbsent: () => Promise.reject(new ObjectStoreError("denied")) });
    expect(await cli(args("release", dir, "--anyway"), { openStore: () => denied })).toBe(0);
    expect((JSON.parse(said.at(-1) as string) as { losses: string[] }).losses.join()).toContain("generation 0");
    expect(store.keys()).toEqual([]);
  });

  it("notices between two rounds that it was replaced, also while it uploads", async () => {
    const dir = makeRun(root, 1);
    const inputs = join(root, "inputs");
    put(inputs, "run-config.json", JSON.stringify(tinyConfig()));
    const replaced = async (): Promise<void> => {
      expect(await cli(["claim", "--run-dir", inputs, "--for", join(root, "elsewhere"), "--bucket", BUCKET])).toBe(0);
    };
    expect(await cli(args("push", dir, "--follow", "--until-generation", "5"), { sleep: replaced })).toBe(3);
    commit(dir, 1);
    rmSync(`${dir}.claim.json`);
    for (const command of ["push", "release"]) {
      expect(await cli(args(command, dir))).toBe(1); // a copy of the run that nobody claimed for
      expect(said.at(-1)).toContain("not_claimed");
    }
    expect(await cli(["claim", "--run-dir", inputs, "--for", dir, "--bucket", BUCKET])).toBe(0); // a third machine, replaced while a part of generation 1 is on its way
    removeDir(join(root, "elsewhere.claim.json"));
    const busy = Object.assign(Object.create(store) as InMemoryObjectStore, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: async (key: string, body: Uint8Array) => {
        await store.putIfAbsent(key, body);
        if (key.includes("/parts/") && !existsSync(join(root, "elsewhere.claim.json"))) await replaced();
      },
    });
    expect(await cli(args("push", dir), { openStore: () => busy })).toBe(3);
    expect(store.keys()).not.toContain(indexKey(RUN_KEY, 1));
  });

  it("pushes what is committed and says how far the bucket goes", async () => {
    expect(await cli(args("push", makeRun(root, 2)))).toBe(0);
    expect(said).toEqual(["run-archive: generation 0 is in the bucket", "run-archive: generation 1 is in the bucket", `{"run_key":"${RUN_KEY}","confirmed_generation":1}`]);
  });

  it("stores a run without its games when the push is told to, and every later push and the release go by that", async () => {
    const dir = makeRun(root, 1);
    expect(await cli(args("push", dir, "--without-games"))).toBe(0);
    commit(dir, 1);
    expect(await cli(args("push", dir))).toBe(0);
    commit(dir, 2);
    expect(await cli(args("release", dir, "--anyway"))).toBe(0);
    expect(await cli(args("push", dir, "--without-games"))).toBe(0);
    for (const generation of [0, 1, 2]) {
      const index = JSON.parse(Buffer.from((await store.get(indexKey(RUN_KEY, generation))) as Uint8Array).toString()) as { left_out?: { files: unknown[] } };
      expect(index.left_out?.files, String(generation)).toHaveLength(2);
    }
    expect(await cli(args("release", dir, "--without-games"))).toBe(2);
    expect(said.at(-1)).toContain("--without-games is for push");
  });

  it("does not leave out the games of a run that is stored with them, or that reads them again", async () => {
    const dir = makeRun(root, 1);
    expect(await cli(args("push", dir))).toBe(0);
    commit(dir, 1);
    expect(await cli(args("push", dir, "--without-games"))).toBe(1);
    expect(said.at(-1)).toContain("games_rule_changed");
    expect(store.keys()).not.toContain(indexKey(RUN_KEY, 1));
    const config = JSON.parse(readFileSync(join(dir, "run-config.json"), "utf8")) as { ppo: object };
    put(dir, "run-config.json", JSON.stringify({ ...config, ppo: { ...config.ppo, search_distill: {} } }));
    expect(() => chooseWithoutGames(dir, false)).toThrow("a run with search distillation reads the games");
    expect(isWithoutGames(dir)).toBe(false);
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

  it("goes on after the last generation until the watchdog has judged it, and stores the stop that may give", async () => {
    const dir = makeRun(root, 2);
    const watch = (name: string, text: string): string => put(`${dir}.watch`, name, text);
    watch("watch.json", watchState({ exit_code: null, judged_generation: 0 }));
    let rounds = 0;
    const sleep = (): Promise<void> => {
      rounds += 1;
      watch("stop.json", stopRecord());
      watch("watch.json", watchState({ exit_code: 20, judged_generation: 1, used_seconds: 90 }));
      return Promise.resolve();
    };
    expect(await cli(args("push", dir, "--follow", "--until-generation", "1"), { sleep })).toBe(0);
    expect(rounds).toBe(1);
    const newest = (await store.list(watchPrefix(RUN_KEY))).at(-1) as string;
    expect(JSON.parse(Buffer.from((await store.get(newest)) as Uint8Array).toString())).toMatchObject({ judged_generation: 1, used_seconds: 90, stop: { cause: "collapse" } });
  });

  it("stores a stop that came while the last judgement was read", async () => {
    const dir = makeRun(root, 2);
    put(`${dir}.watch`, "watch.json", watchState({ exit_code: null, judged_generation: 1 }));
    const late = Object.assign(Object.create(store) as InMemoryObjectStore, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: async (key: string, body: Uint8Array) => {
        await store.putIfAbsent(key, body);
        if (key === watchKey(RUN_KEY, 0)) put(`${dir}.watch`, "stop.json", stopRecord());
      },
    });
    expect(await cli(args("push", dir, "--follow", "--until-generation", "1"), { openStore: () => late })).toBe(0);
    expect(await store.list(stopsPrefix(RUN_KEY))).toHaveLength(1);
  });

  it("does not wait for a judgement that will not come: the run has ended, or nobody watched it", async () => {
    const dir = makeRun(root, 2);
    expect(await cli(args("push", dir, "--follow", "--until-generation", "1"))).toBe(0);
    put(`${dir}.watch`, "watch.json", watchState({ exit_code: 0, judged_generation: 0, used_seconds: 90 }));
    expect(await cli(args("push", dir, "--follow", "--until-generation", "1"))).toBe(0);
  });

  it("waits until a judged run has ended, so that the same push given again stores nothing more", async () => {
    const dir = makeRun(root, 2);
    const state = (change: object): string => put(`${dir}.watch`, "watch.json", watchState({ pid: 11, started: { pid: 12 }, judged_generation: 1, ...change }));
    state({ exit_code: null, used_seconds: 60 }); // judged, while the loop is still ending
    let alive = true;
    const sleep = (): Promise<void> => {
      state({ exit_code: 0, used_seconds: 75 });
      alive = false;
      return Promise.resolve();
    };
    const push = (): Promise<number> => cli(args("push", dir, "--follow", "--until-generation", "1"), { sleep, alive: () => alive });
    expect(await push()).toBe(0);
    const held = store.keys();
    expect(await push()).toBe(0);
    expect(store.keys()).toEqual(held);
    expect(alive).toBe(false);
  });

  it("does not wait for the metrics of a stopped run's last generation once nothing of the run lives", async () => {
    const dir = makeRun(root, 2);
    commit(dir, 2, { metrics: false });
    put(`${dir}.watch`, "watch.json", watchState({ pid: 11, started: { pid: 12 }, judged_generation: 1 }));
    put(`${dir}.watch`, "stop.json", stopRecord());
    let ending = 2; // the watchdog is still ending the run, which may write them yet
    const sleep = (): Promise<void> => Promise.resolve(void (ending -= 1));
    expect(await cli(args("push", dir, "--follow", "--until-generation", "50"), { sleep, alive: () => ending > 0 })).toBe(0);
    expect(ending).toBe(0);
    expect(said.at(-1)).toContain('"confirmed_generation":2');
  });

  it("stores a last generation without metrics in one push only when the watched run has ended", async () => {
    const dir = makeRun(root, 1);
    commit(dir, 1, { metrics: false });
    expect(await cli(args("push", dir))).toBe(0); // nobody knows whether this run has ended
    expect(said.at(-1)).toContain('"confirmed_generation":0');
    put(`${dir}.watch`, "watch.json", watchState({ pid: 11, started: { pid: 12 } }));
    expect(await cli(args("push", dir), { alive: (pid) => pid === 12 })).toBe(0);
    expect(said.at(-1)).toContain('"confirmed_generation":0');
    expect(await cli(args("push", dir))).toBe(0);
    expect(said.at(-1)).toContain('"confirmed_generation":1');
  });

  it("tries again while the run's records are being changed", async () => {
    const dir = makeRun(root, 1);
    put(dir, "native/.own-model-check-next.json", "{}");
    const sleep = (): Promise<void> => Promise.resolve(rmSync(join(dir, "native/.own-model-check-next.json")));
    expect(await cli(args("push", dir, "--follow", "--until-generation", "0"), { sleep })).toBe(0);
    expect(said[0]).toContain("run_busy");
  });

  it("checks the credential for a run that has only its config, before it starts", async () => {
    put(root, "inputs/run-config.json", JSON.stringify(tinyConfig()));
    put(root, "inputs/dataset/teams.jsonl", "");
    expect(await cli(args("check", join(root, "inputs")))).toBe(0);
    expect(said).toEqual([`{"run_key":"${RUN_KEY}","generations":0,"delete_denied":true}`]);
    expect(existsSync(join(root, "inputs.push"))).toBe(false);
  });

  it("stores the finished evaluations by a command of their own", async () => {
    const dir = makeRun(root, 1);
    evaluate(dir, "progress", 0);
    evaluate(dir, "progress-open", 0);
    expect(await cli(args("push-evaluations", dir))).toBe(0);
    expect(said).toEqual([`{"run_key":"${RUN_KEY}","evaluations":{"progress":0,"progress-open":0}}`]);
    put(`${dir}.progress`, ".g000005.partial/x", "");
    expect(await cli(args("push-evaluations", dir))).toBe(1);
    expect(said.at(-1)).toContain("evaluation_unfinished");
    removeDir(`${dir}.progress/.g000005.partial`);
    evaluate(dir, "progress-eval", 0, { teams: { evaluation_dataset_hash: "8".repeat(64) } });
    expect(await cli(args("push-evaluations", dir))).toBe(1);
    expect(said.at(-1)).toContain("evaluation_private");
    const asked: string[] = [];
    const syntheticDataset = (at: string, format: string): string => (asked.push(at, format), "8".repeat(64));
    const named = args("push-evaluations", dir, "--evaluation-dataset", join(root, "eval"));
    expect(await cli(named, { syntheticDataset: () => { throw new Error("team 7 is not synthetic"); } })).toBe(1);
    expect(said.at(-1)).toContain("evaluation_private");
    expect(said.join()).not.toContain("team 7");
    expect(await cli(named, { syntheticDataset })).toBe(0);
    expect(asked).toEqual([join(root, "eval"), tinyConfig().format_id]);
    // Two sets of evaluation teams, each named: the results of both are stored.
    evaluate(dir, "progress-second", 0, { teams: { evaluation_dataset_hash: "9".repeat(64) } });
    expect(await cli(named, { syntheticDataset })).toBe(1); // the second set was not named
    const both = [...named, "--evaluation-dataset", join(root, "second")];
    expect(await cli(both, { syntheticDataset: (at) => (at.endsWith("second") ? "9" : "8").repeat(64) })).toBe(0);
    expect(said.at(-1)).toContain('"progress-second":0');
    expect(await cli(args("push", dir, "--evaluation-dataset", "x"))).toBe(2);
    expect(await cli(args("push-evaluations", dir, "--follow", "--until-generation", "1"))).toBe(2);
  });

  it("follows the evaluations: each is stored once it rests, until another machine has the run", async () => {
    const dir = makeRun(root, 1);
    put(`${dir}.watch`, "watch.json", watchState({ pid: 4242 }));
    evaluate(dir, "progress", 0);
    evaluate(dir, "plateau", 0);
    const dataset = join(root, "eval");
    const later = (): void => {
      mkdirSync(dataset);
      evaluate(dir, "progress-eval", 0, { teams: { evaluation_dataset_hash: "8".repeat(64) } });
    };
    let runs = true;
    const heard = (): string[] => said.splice(0);
    const isStored = (name: string): string => `run-archive: the evaluation results in ${name} are in the bucket`;
    let unlock: (() => void) | null = null;
    const rounds: (() => void)[] = [
      () => expect(heard()).toEqual([]), // no claim yet: the push of the run makes it
      () => undefined, // seen
      () => (expect(heard()).toEqual([isStored("progress")]), later()),
      () => (expect(heard()).toEqual([]), (unlock = lockFile(join(`${dir}.progress-eval`, ".lock")))),
      () => (expect(heard()).toEqual([]), unlock?.()), // it is being played
      () => (expect(heard()).toEqual([isStored("progress-eval")]), (runs = false)),
      () => undefined,
      () => (expect(heard()).toEqual([isStored("plateau")]), put(`${dir}.progress`, "g000000/more.json", "{}")),
      () => undefined,
      () => expect(heard().join()).toContain("evaluation_changed"),
      () => (expect(heard()).toEqual([]), evaluate(dir, "progress-last", 0)), // the same files are not tried again
      () => store.seed(claimKey(RUN_KEY, 2), Buffer.from("{}")),
    ];
    let round = 0;
    const sleep = async (): Promise<void> => {
      rounds[round]?.();
      if (round === 0) await takeClaim(store, await openRun(dir));
      round += 1;
      if (round > rounds.length) throw new Error("it should have ended");
    };
    const deps = { sleep, alive: () => runs, syntheticDataset: () => "8".repeat(64) };
    expect(await cli(args("push-evaluations", dir, "--follow", "--evaluation-dataset", dataset), deps)).toBe(3);
    expect(said.at(-1)).toContain("superseded");
    expect(await cli(args("push-evaluations", dir))).toBe(3); // by hand as well
    expect(await cli(args("check", dir, "--follow"))).toBe(2);
  });

  /** Follow the evaluations of a run this machine has; `rounds` says what happens between two looks. */
  const following = async (dir: string, rounds: number, between: (round: number) => void, change: Partial<RunArchiveDeps> = {}, ...more: string[]): Promise<string[]> => {
    await takeClaim(store, await openRun(dir));
    let round = 0;
    const sleep = (): Promise<void> => {
      if (round === rounds) store.seed(claimKey(RUN_KEY, 2), Buffer.from("{}"));
      if (round > rounds + 2) return Promise.reject(new Error("it should have ended"));
      if (round === rounds) evaluate(dir, "progress-end", 0);
      if (round < rounds) between(round);
      round += 1;
      return Promise.resolve();
    };
    expect(await cli(args("push-evaluations", dir, "--follow", ...more), { sleep, ...change })).toBe(3);
    return said.slice(0, -1);
  };

  it("says once that results with a link among them, or behind one, are not stored", async () => {
    const dir = makeRun(root, 1);
    evaluate(dir, "progress-a", 0);
    symlinkSync("/etc/hostname", `${dir}.progress-a/g000000/link.json`);
    evaluate(join(root, "other"), "progress", 0);
    symlinkSync(join(root, "other.progress"), `${dir}.progress-b`);
    const heard = await following(dir, 6, () => undefined);
    for (const name of ["progress-a", "progress-b"]) expect(heard.filter((line) => line.includes(`results in ${name} are not stored`))).toHaveLength(1);
    expect(heard.join()).not.toContain("are in the bucket");
    // `release` counts them as lost as well.
    rmSync(`${dir}.claim.json`);
    store = newStore();
    expect(await cli(args("release", dir))).toBe(1);
    expect(said.join()).toContain("the evaluation results in progress-b");
  });

  it("waits for a dataset that is being made, and says so once when it stays unreadable", async () => {
    const dir = makeRun(root, 1);
    const dataset = join(root, "eval");
    mkdirSync(dataset);
    evaluate(dir, "progress", 0, { teams: { evaluation_dataset_hash: "8".repeat(64) } });
    let reads = 0;
    const halfMade = (until: number) => (): string => {
      reads += 1;
      if (reads <= until) throw new Error("half made");
      return "8".repeat(64);
    };
    expect(await following(dir, 6, () => undefined, { syntheticDataset: halfMade(3) }, "--evaluation-dataset", dataset)).toEqual(["run-archive: the evaluation results in progress are in the bucket"]);

    store = newStore();
    said = [];
    rmSync(`${dir}.claim.json`);
    removeDir(`${dir}.progress-end`);
    reads = 0;
    const seen: number[] = [];
    // Unreadable for good, until a file of it changes in round 20: then it is read again.
    const heard = await following(dir, 24, (round) => (seen.push(reads), round === 20 && put(dataset, "more", "x")), { syntheticDataset: halfMade(10) }, "--evaluation-dataset", dataset);
    expect([seen[12], seen[20]]).toEqual([10, 10]); // a bounded number of times
    expect(heard.filter((line) => line.includes("are not stored"))).toHaveLength(1);
    expect(heard.at(-1)).toContain("progress are in the bucket");
  });

  it("stores no evaluation from a copy without a claim, and says what to do instead", async () => {
    const dir = makeRun(root, 1);
    evaluate(dir, "progress", 0);
    await takeClaim(store, await openRun(dir), join(root, "elsewhere"));
    const held = store.keys();
    expect(await cli(args("push-evaluations", dir))).toBe(1);
    expect(said.at(-1)).toMatch(/not_claimed: .*only if no machine plays the run any more, give `claim` first/);
    expect(store.keys()).toEqual(held);
    expect(await cli(["claim", "--run-dir", dir, "--for", dir, "--bucket", BUCKET])).toBe(0);
    expect(await cli(args("push-evaluations", dir))).toBe(0);
  });

  it("refuses a second push, and a run config that names somebody, before anything is stored", async () => {
    const dir = makeRun(root, 1);
    const unlock = lockPush(dir);
    expect(await cli(args("push", dir))).toBe(1);
    expect(said.at(-1)).toContain("push_running");
    unlock();
    // The first of two equal keys: no parser shows it, but it would be in the bucket.
    writeFileSync(join(dir, "run-config.json"), `{"lineage_id":"/home/ada",${JSON.stringify(tinyConfig()).slice(1)}`);
    for (const command of ["check", "push"]) {
      expect(await cli(args(command, dir))).toBe(1);
      expect(said.at(-1)).toContain("record_personal");
    }
    expect(store.writes).toEqual([]);
  });

  it("leaves a heartbeat while it follows, with what is failing", async () => {
    const dir = makeRun(root, 1);
    const beats: (string | null)[] = [];
    const beat = (): void => void beats.push((JSON.parse(readFileSync(pushHeartbeatFile(dir), "utf8")) as { failing: string | null }).failing);
    let rounds = 0;
    const flaky = Object.assign(Object.create(store) as InMemoryObjectStore, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: (key: string, body: Uint8Array) => (beat(), rounds === 0 ? Promise.reject(new ObjectStoreError("denied")) : store.putIfAbsent(key, body)),
    });
    const sleep = (): Promise<void> => (beat(), (rounds += 1), Promise.resolve());
    expect(await cli(args("push", dir, "--follow", "--until-generation", "0"), { openStore: () => flaky, sleep })).toBe(0);
    expect(beats.slice(0, 3)).toEqual(["not_checked_yet", "denied", "denied"]);
    const last = JSON.parse(readFileSync(pushHeartbeatFile(dir), "utf8")) as { heartbeat_unix: number; pid: number };
    expect(Math.abs(last.heartbeat_unix - Date.now() / 1000)).toBeLessThan(60);
    expect(last.pid).toBe(process.pid);
  });

  describe("release", () => {
    const stopped = (generations: number): string => {
      const dir = makeRun(root, generations);
      put(`${dir}.watch`, "watch.json", watchState({ pid: 11, started: { pid: 12 }, judged_generation: 1 }));
      put(`${dir}.watch`, "stop.json", stopRecord());
      return dir;
    };

    it("stores what is left, the last seconds and a generation without metrics too, and lets the machine go", async () => {
      const dir = stopped(2);
      expect(await cli(args("push", dir))).toBe(0);
      commit(dir, 2, { metrics: false });
      put(`${dir}.watch`, "watch.json", watchState({ pid: 11, judged_generation: 1, used_seconds: 70 }));
      expect(await cli(args("release", dir))).toBe(0);
      expect(said.at(-1)).toBe(`{"run_key":"${RUN_KEY}","release":true,"losses":[]}`);
      const newest = JSON.parse(Buffer.from((await store.get(watchKey(RUN_KEY, 1))) as Uint8Array).toString()) as { used_seconds: number; stop: object };
      expect([newest.used_seconds, newest.stop !== undefined]).toEqual([70, true]);
      expect(await store.head(indexKey(RUN_KEY, 2))).not.toBeNull();
    });

    it("refuses while the watchdog or the run is going", async () => {
      const dir = stopped(1);
      for (const pid of [11, 12]) expect(await cli(args("release", dir), { alive: (found) => found === pid })).toBe(1);
      expect(said.every((line) => line.includes("run_going"))).toBe(true);
      expect(store.writes).toEqual([]);
      put(`${dir}.watch`, "watch.json", "{");
      expect(await cli(args("release", dir))).toBe(1);
      expect(said.at(-1)).toContain("watch_invalid");
    });

    it("names what would be lost, and gives the machine up only when told to go on", async () => {
      const dir = stopped(1);
      expect(await cli(args("push", dir))).toBe(0);
      commit(dir, 1);
      commit(dir, 2);
      put(`${dir}.watch`, "watch.json", watchState({ judged_generation: 2 }));
      const down = Object.assign(Object.create(store) as InMemoryObjectStore, { list: (prefix: string) => store.list(prefix), get: (key: string) => store.get(key), putIfAbsent: () => Promise.reject(new ObjectStoreError("denied")) });
      said = [];
      expect(await cli(args("release", dir), { openStore: () => down })).toBe(1);
      expect(said).toEqual([
        expect.stringContaining("so lost with this machine: that the run was stopped, and the hours used (object store refused: the store refused the credentials"),
        expect.stringContaining("lost with this machine: generations 1 to 2 (object store refused"),
        expect.stringContaining("release_refused: keep the machine"),
      ]);
      expect(await cli(args("release", dir, "--anyway"), { openStore: () => down })).toBe(0);
      expect((JSON.parse(said.at(-1) as string) as { losses: string[] }).losses).toHaveLength(2);
    });

    it("says what cannot be seen any more when the credential has expired", async () => {
      const dir = stopped(1);
      expect(await cli(args("push", dir))).toBe(0);
      const denied = () => Promise.reject(new ObjectStoreError("denied"));
      const expired = Object.assign(Object.create(store) as InMemoryObjectStore, { list: denied, get: denied, putIfAbsent: denied });
      expect(await cli(args("push", dir), { openStore: () => expired })).toBe(1);
      said = [];
      const sleep = () => Promise.resolve();
      expect(await cli(args("release", dir), { openStore: () => expired, deleteIsDenied: denied, sleep })).toBe(1);
      expect(said).toEqual([
        expect.stringContaining("store: denied"),
        expect.stringContaining("store: denied"),
        expect.stringContaining("that the run was stopped, and the hours used"),
        expect.stringContaining("the generations up to 0: they were stored, but it cannot be seen that they still are"),
        expect.stringContaining("release_refused"),
      ]);
    });

    it("asks about the delete again when the listing works after a failure, and stores nothing before that", async () => {
      const dir = stopped(1);
      const flaky = (failures: number): InMemoryObjectStore => {
        let left = failures;
        return Object.assign(Object.create(store) as InMemoryObjectStore, {
          list: (prefix: string) => (left-- > 0 ? Promise.reject(new ObjectStoreError("unavailable")) : store.list(prefix)),
          get: (key: string) => store.get(key),
          putIfAbsent: (key: string, body: Uint8Array) => store.putIfAbsent(key, body),
        });
      };
      const sleep = () => Promise.resolve();
      expect(await cli(args("release", dir), { openStore: () => flaky(1), deleteIsDenied: () => Promise.resolve(false), sleep })).toBe(1);
      expect(said.at(-1)).toContain("delete_allowed");
      expect(await cli(args("release", dir), { openStore: () => flaky(2), deleteIsDenied: () => Promise.resolve(false), sleep })).toBe(1); // it works again, unchecked
      expect(said.at(-1)).toContain("release_refused");
      expect(store.writes).toEqual([]);
      expect(await cli(args("release", dir), { openStore: () => flaky(1), sleep })).toBe(0);
    });

    it("names a stop that has lost the watchdog's state, also when the bucket has an older record", async () => {
      const dir = stopped(1);
      rmSync(`${dir}.watch/stop.json`);
      expect(await cli(args("push", dir))).toBe(0);
      put(`${dir}.watch`, "stop.json", stopRecord());
      rmSync(`${dir}.watch/watch.json`);
      said = [];
      expect(await cli(args("release", dir))).toBe(1);
      expect(said[0]).toContain("lost with this machine: that the run was stopped: there is a stop record");
      rmSync(`${dir}.watch/stop.json`);
      said = [];
      expect(await cli(args("release", dir))).toBe(1);
      expect(said[0]).toContain("the watchdog has left no state");
    });

    it("stores the evaluations beside the run, and refuses while one is not stored", async () => {
      const dir = stopped(1);
      evaluate(dir, "progress", 0);
      put(`${dir}.progress`, ".g000005.partial/x", "");
      expect(await cli(args("release", dir))).toBe(1);
      expect(said.join("\n")).toContain("so lost with this machine: the evaluation results in progress (run archive refused: an evaluation was begun and did not finish");
      removeDir(`${dir}.progress/.g000005.partial`);
      put(`${dir}.matches`, "x", "");
      expect(await cli(args("release", dir))).toBe(0);
      expect(said.join("\n")).toContain("not stored: the directory run.matches beside the run");
      expect(await store.head(evaluationKey(RUN_KEY, "progress", 0))).not.toBeNull();
    });

    it("refuses while a push is going on, and ends with the lock given back", async () => {
      const dir = stopped(1);
      const unlock = lockPush(dir);
      expect(await cli(args("release", dir))).toBe(1);
      expect(said.at(-1)).toContain("push_running");
      unlock();
      expect(await cli(args("release", dir))).toBe(0);
      lockPush(dir)();
    });

    it("says so when no watchdog has left a state, or only the last hours and generation are missing", async () => {
      const dir = makeRun(root, 1);
      expect(await cli(args("release", dir))).toBe(1);
      expect(said.some((line) => line.includes("the watchdog has left no state"))).toBe(true);
      put(`${dir}.watch`, "watch.json", watchState());
      commit(dir, 1);
      writeFileSync(join(dir, "generations/g000001/episodes/a.json"), "changed");
      const down = Object.assign(Object.create(store) as InMemoryObjectStore, { list: (prefix: string) => store.list(prefix), get: (key: string) => store.get(key), putIfAbsent: () => Promise.reject(new Error("secret detail")) });
      said = [];
      expect(await cli(args("release", dir), { openStore: () => down })).toBe(1);
      expect(said[0]).toBe("run-archive: not known to be in the bucket, so lost with this machine: the hours used since the last stored record (it could not be stored)");
      expect(said[1]).toContain("lost with this machine: generation 1 (");
    });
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
    [["push", "--run-dir", "x", "--bucket", BUCKET, "--anyway"]],
    [["release", "--run-dir", "x", "--bucket", BUCKET, "--follow", "--until-generation", "1"]],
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
    expect(said.at(-1)).toMatch(new RegExp(`^{"run_key":"${RUN_KEY}","generations":2,"objects":[0-9]+,"slim":false}$`));
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", join(root, "back"), "--bucket", BUCKET], deps)).toBe(1);
    expect(said.at(-1)).toContain("output_exists");
    const again = (...more: string[]): Promise<number> => cli(["pull", "--run-key", RUN_KEY, "--out", join(root, more.join("")), "--bucket", BUCKET, ...more], deps);
    expect(await again("--to-generation", "0", "--read-only")).toBe(0);
    expect(said.at(-1)).toContain('"generations":1');
    expect(await again("--slim")).toBe(0);
    expect(said.at(-1)).toContain('"slim":true');
    expect(await again("--to-go-on")).toBe(0);
    expect(await again("--to-go-on", "--slim")).toBe(2);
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
