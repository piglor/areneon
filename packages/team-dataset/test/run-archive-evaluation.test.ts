import { existsSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { InMemoryObjectStore, ObjectStoreError } from "@areneon/object-store";
import { jcs, type Json, readProgressEvaluationRecord } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type ArchivedRun, evaluationKey, openRun, RunArchiveError, runArchiveLayout } from "../src/run-archive.ts";
import { evaluationIsHere, evaluationRoots, pushEvaluation, storedEvaluations, unknownBeside } from "../src/run-archive-evaluation.ts";
import { pullRun } from "../src/run-archive-pull.ts";
import { lockFile, pushCommitted } from "../src/run-archive-push.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import { DATASET_HASH, evaluate, makeRun, newStore, put, removeDir, RUN_KEY, sample, scratchDir, watchState } from "./run-archive-support.ts";

let root: string;
let dir: string;
let run: ArchivedRun;
let store: InMemoryObjectStore;
beforeEach(async () => {
  root = scratchDir();
  dir = makeRun(root, 1);
  run = await openRun(dir);
  store = newStore();
});
afterEach(() => removeDir(root));

const code = async (action: () => Promise<unknown>): Promise<string> => {
  try {
    await action();
  } catch (error) {
    if (error instanceof RunArchiveError) return error.code;
    throw error;
  }
  return "none";
};
const push = (name = "progress"): Promise<number> => pushEvaluation(store, run, name, [], 50);
const altered = async (change: Record<string, Uint8Array | null>): Promise<InMemoryObjectStore> => {
  const copy = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
  for (const key of store.keys()) if (change[key] === undefined) copy.seed(key, (await store.get(key)) as Uint8Array);
  for (const [key, bytes] of Object.entries(change)) if (bytes !== null) copy.seed(key, bytes);
  return copy;
};

describe("storing the evaluations of a run", () => {
  it("finds the roots beside the run, and nothing else", () => {
    for (const name of ["progress", "progress-open", "plateau", "push", "watch", "pull", "private", "progress-A"]) put(`${dir}.${name}`, "x", "");
    put(`${dir}-2.progress`, "x", "");
    put(root, "run.progress-file", "");
    expect(evaluationRoots(dir)).toEqual(["plateau", "progress", "progress-open"]);
  });

  it("stores a root with its log of looks once, and again only when there is more", async () => {
    evaluate(dir, "progress", 40);
    expect(await push()).toBe(0);
    const before = store.keys();
    expect(await push()).toBe(0);
    expect(store.keys()).toEqual(before);
    evaluate(dir, "progress", 45);
    expect(await push()).toBe(1);
    const [stored] = await storedEvaluations(store, RUN_KEY);
    expect(stored?.files.map((file) => file.path)).toEqual([
      "progress.looks.jsonl",
      ...["g000040", "g000045"].flatMap((name) => ["games/a-0.json", "manifest.json", "progress.json"].map((path) => `progress/${name}/${path}`)),
    ]);
    expect(evaluationIsHere(dir, stored as never)).toBe(true);
  });

  it("refuses an evaluation that is still going on or did not finish", async () => {
    evaluate(dir, "progress", 40);
    const unlock = lockFile(`${dir}.progress/.lock`) as () => void;
    expect(await code(push)).toBe("evaluation_running");
    unlock();
    put(`${dir}.progress`, ".g000045.partial/progress.json", "{}");
    expect(await code(push)).toBe("evaluation_unfinished");
    expect(store.writes).toEqual([]);
    evaluate(dir, "plateau", 25);
    put(`${dir}.plateau`, ".g000050.partial/progress.json", "{}"); // its run was stopped in the middle of the match
    expect(await push("plateau")).toBe(0);
  });

  it("refuses results that are not what their manifest says, or a stored copy", async () => {
    evaluate(dir, "progress", 40);
    const file = `${dir}.progress/g000040/progress.json`;
    const good = readFileSync(file);
    const changes: [() => unknown, () => unknown][] = [
      [() => writeFileSync(file, "{}"), () => writeFileSync(file, good)],
      [() => put(`${dir}.progress`, "g000040/extra.json", ""), () => rmSync(`${dir}.progress/g000040/extra.json`)],
      [() => put(`${dir}.progress`, "notes.txt", ""), () => rmSync(`${dir}.progress/notes.txt`)],
      [() => put(`${dir}.progress`, "g000045/progress.json", ""), () => removeDir(`${dir}.progress/g000045`)],
    ];
    for (const [change, back] of changes) {
      change();
      expect(await code(push)).toBe("evaluation_changed");
      back();
    }
    symlinkSync(file, `${dir}.progress/g000040/link.json`);
    expect(await code(push)).not.toBe("none");
    rmSync(`${dir}.progress/g000040/link.json`);
    expect(store.writes).toEqual([]);
    await push();
    const looks = `${dir}.progress.looks.jsonl`;
    const log = readFileSync(looks);
    writeFileSync(looks, log.toString().replace('"games":2', '"games":3')); // the log was written again
    expect(await code(push)).toBe("evaluation_changed");
    writeFileSync(looks, log);
    removeDir(`${dir}.progress/g000040`);
    evaluate(dir, "progress", 45);
    expect(await code(push)).toBe("evaluation_changed"); // what was stored is gone here
  });

  it.each([
    ["a record of the private class", { record: { data_class: "private" } }],
    ["a game of the private class", { game: { data_class: "private" } }],
    ["another team dataset than the run's", { teams: { dataset_hash: "7".repeat(64) } }],
    ["evaluation teams nobody has named", { teams: { evaluation_dataset_hash: "8".repeat(64) } }],
    ["a look of a private test", { look: { command: "private-test" } }],
    ["a look of a command that is not known", { look: { command: "other" } }],
    ["a look with a field that is not known", { look: { teams: "x" } }],
    ["a look at another run", { look: { run_id: "another-run" } }],
    ["another run's record", { record: { run_id: "another-run" } }],
    ["another run's config", { record: { run_config_hash: "a".repeat(64) } }],
    ["another run's game", { game: { run_id: "another-run" } }],
    ["another generation's record", { record: { generation: 39 } }],
    ["a record that is none", { record: { schema_version: 9 } }],
  ])("takes %s for private: nothing is stored", async (_, change) => {
    evaluate(dir, "progress", 40, change);
    expect(await code(push)).toBe("evaluation_private");
    expect(store.writes).toEqual([]);
    removeDir(`${dir}.progress`);
    rmSync(`${dir}.progress.looks.jsonl`);
    evaluate(dir, "progress", 40); // the control
    expect(await push()).toBe(0);
  });

  it("takes a file that is no part of a public evaluation for private, also when its manifest lists it", async () => {
    evaluate(dir, "progress", 40);
    const manifest = `${dir}.progress/g000040/manifest.json`;
    const whole = readFileSync(manifest, "utf8");
    for (const path of ["private-test-1.json", "games/x/y.json", "teams.txt", "replay-7f3a.html"]) {
      const hash = put(`${dir}.progress/g000040`, path, "{}");
      const value = JSON.parse(whole) as { files: object };
      writeFileSync(manifest, JSON.stringify({ ...value, files: { ...value.files, [path]: hash } }));
      expect(await code(push), path).toBe("evaluation_private");
      const message = await push().then(() => "", (error: Error) => error.message);
      expect(message).toContain("only those are allowed"); // a harmless page as well: say what may be there, never what was
      expect(message).not.toContain(path);
      rmSync(`${dir}.progress/g000040/${path}`);
    }
    writeFileSync(manifest, JSON.stringify({ ...(JSON.parse(whole) as object), files: {} })); // a generation without its record
    for (const path of ["progress.json", "games"]) removeDir(`${dir}.progress/g000040/${path}`);
    expect(await code(push)).toBe("evaluation_private");
    expect(store.writes).toEqual([]);
  });

  it("takes a record of the first version for private: it could not say that other teams played", async () => {
    evaluate(dir, "plateau", 25);
    const [file, manifest] = [`${dir}.plateau/g000025/progress.json`, `${dir}.plateau/g000025/manifest.json`];
    const { run_id, run_config_hash, generation } = JSON.parse(readFileSync(file, "utf8")) as Record<string, unknown>;
    const first = { ...sample("progress-evaluation-record/valid/baseline-match.json"), run_id, run_config_hash, generation };
    const record = { ...first, teams: { ...(first as unknown as { teams: object }).teams, dataset_hash: DATASET_HASH } };
    expect(readProgressEvaluationRecord(record).teams.dataset_hash).toBe(DATASET_HASH); // sound in every other way
    const hash = put(`${dir}.plateau`, "g000025/progress.json", JSON.stringify(record));
    const value = JSON.parse(readFileSync(manifest, "utf8")) as { files: object };
    writeFileSync(manifest, JSON.stringify({ ...value, files: { ...value.files, "progress.json": hash } }));
    expect(await code(() => push("plateau"))).toBe("evaluation_private");
    expect(store.writes).toEqual([]);
  });

  it("accepts evaluation teams that were verified as synthetic", async () => {
    evaluate(dir, "progress", 40, { teams: { evaluation_dataset_hash: "8".repeat(64) } });
    expect(await code(() => pushEvaluation(store, run, "progress", ["9".repeat(64)], 50))).toBe("evaluation_private");
    expect(await pushEvaluation(store, run, "progress", ["8".repeat(64)], 50)).toBe(0);
  });

  it("names the directories beside the run that nobody stores", () => {
    for (const name of ["run.progress", "run.push", "run.pull", "run.watch", "run.plateau", "run.matches", "run.progress-B", "run2.x"]) put(root, `${name}/x`, "");
    expect(unknownBeside(dir)).toEqual(["run.matches", "run.progress-B"]);
  });

  it("stores nothing that names a home directory", async () => {
    evaluate(dir, "progress", 40);
    const looks = `${dir}.progress.looks.jsonl`;
    writeFileSync(looks, readFileSync(looks, "utf8").replace("2026-01-01T00:00:00Z", "\\u002fhome/ada"));
    expect(await code(push)).toBe("record_personal");
    expect(store.writes).toEqual([]);
  });

  it("reads back what it stored: another object under the same name is refused, an answer that was lost is not", async () => {
    evaluate(dir, "progress", 40);
    const lost = Object.assign(Object.create(store) as InMemoryObjectStore, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: async (key: string, body: Uint8Array) => {
        await store.putIfAbsent(key, body);
        throw new ObjectStoreError("exists");
      },
    });
    expect(await pushEvaluation(lost, run, "progress", [], 50)).toBe(0);
    const key = evaluationKey(RUN_KEY, "progress", 0);
    const other = await altered({ [key]: null });
    const raced = Object.assign(Object.create(other) as InMemoryObjectStore, {
      list: (prefix: string) => other.list(prefix),
      get: (at: string) => (at === key ? Promise.resolve(new Uint8Array([1])) : other.get(at)),
      putIfAbsent: (at: string, body: Uint8Array) => other.putIfAbsent(at, body),
    });
    expect(await code(() => pushEvaluation(raced, run, "progress", [], 50))).toBe("evaluation_invalid");
    const fresh = await altered({ [key]: null });
    const down = Object.assign(Object.create(fresh) as InMemoryObjectStore, { list: (prefix: string) => fresh.list(prefix), get: (at: string) => fresh.get(at), putIfAbsent: (at: string, body: Uint8Array) => (at === key ? Promise.reject(new ObjectStoreError("denied")) : fresh.putIfAbsent(at, body)) });
    await expect(pushEvaluation(down, run, "progress", [], 50)).rejects.toMatchObject({ code: "denied" });
  });

  it("refuses stored copies that do not hold together", async () => {
    evaluate(dir, "progress", 40);
    await push();
    evaluate(dir, "progress", 45);
    await push();
    const [first, second] = [evaluationKey(RUN_KEY, "progress", 0), evaluationKey(RUN_KEY, "progress", 1)];
    const index = JSON.parse(Buffer.from((await store.get(first)) as Uint8Array).toString()) as Record<string, Json> & { files: Json[] };
    const forged = (change: object): Uint8Array => Buffer.from(jcs({ ...index, ...change } as Json));
    const escape = [{ ...(index.files[0] as object), path: "progress/../../x" }, ...index.files.slice(1)];
    for (const bytes of [null, new Uint8Array([1]), forged({ root: "plateau" }), forged({ run_key: "x" }), forged({ extra: 1 }), forged({ files: [] }), forged({ files: escape }), forged({ previous: "a".repeat(64) }), Buffer.from(JSON.stringify(index, null, 1))]) {
      const other = await altered({ [first]: bytes });
      expect(await code(() => storedEvaluations(other, RUN_KEY))).toBe("evaluation_invalid");
    }
    const changed = await altered({ [first]: forged({ segment_size: 50, run_config_hash: "e".repeat(64) }) });
    expect(await code(() => storedEvaluations(changed, RUN_KEY))).toBe("evaluation_invalid"); // the second names another first
    expect((await storedEvaluations(await altered({ [second]: null }), RUN_KEY))[0]?.sequence).toBe(0);
  });
});

describe("pulling them back", () => {
  const out = (): string => join(root, "home/run");
  const pull = (slim: boolean, from = store) => pullRun({ store: from, runKey: RUN_KEY, out: out(), provenance: () => undefined, sheetConfig: () => "", slim });
  beforeEach(async () => {
    put(`${dir}.watch`, "watch.json", watchState());
    const watch = await WatchLog.open(store, run);
    await watch.push();
    await pushCommitted(store, run, { watch: 0 });
    for (const [name, generation] of [["progress", 0], ["plateau", 0]] as const) {
      evaluate(dir, name, generation);
      await push(name);
    }
    evaluate(dir, "progress", 5);
    await push();
  });

  it.each([true, false])("brings every evaluation back beside the run (slim: %s), and a new machine goes on with them", async (slim) => {
    await pull(slim);
    const files = (at: string): string[] => (readdirSync(at, { recursive: true }) as string[]).filter((path) => !path.endsWith(".lock")).sort();
    for (const name of ["progress", "plateau"]) {
      expect(files(`${out()}.${name}`)).toEqual(files(`${dir}.${name}`));
      expect(readFileSync(`${out()}.${name}.looks.jsonl`)).toEqual(readFileSync(`${dir}.${name}.looks.jsonl`));
    }
    const there = await openRun(out());
    expect(await pushEvaluation(store, there, "progress", [], 50)).toBe(1);
    evaluate(out(), "progress", 10);
    expect(await pushEvaluation(store, there, "progress", [], 50)).toBe(2);
  });

  it("refuses when results are in the way, or are another run's", async () => {
    put(`${out()}.progress`, "x", "");
    await expect(pull(true)).rejects.toThrow("in the way: run.progress");
    removeDir(`${out()}.progress`);
    const key = evaluationKey(RUN_KEY, "plateau", 0);
    const index = JSON.parse(Buffer.from((await store.get(key)) as Uint8Array).toString()) as Record<string, Json>;
    const other = await altered({ [key]: Buffer.from(jcs({ ...index, run_config_hash: "e".repeat(64) })) });
    expect(await code(() => pull(true, other))).toBe("evaluation_invalid");
    expect(existsSync(out())).toBe(false);
  });
});
