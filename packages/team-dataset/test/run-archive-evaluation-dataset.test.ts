// The dataset named with `--evaluation-dataset`, read by the real reader: a copy of the committed synthetic fixtures whose
// data class is changed, with every hash made again, so that nothing else is wrong with it.
import { cpSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { InMemoryObjectStore } from "@areneon/object-store";
import { ACTIVE_FORMAT, jcs, type Json } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, expect, it } from "vitest";
import { BUCKET, ENV_TOKEN } from "../../object-store/test/support.ts";
import { runArchiveLayout } from "../src/run-archive.ts";
import { runArchiveCli } from "../src/run-archive-cli.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { hashIndex } from "../src/dataset-reader.ts";
import { evaluate, makeRun, removeDir, RUN_KEY, scratchDir } from "./run-archive-support.ts";
import { engine } from "./support.ts";

const FIXTURES = join(fileURLToPath(new URL("../../../", import.meta.url)), "fixtures/teams", ACTIVE_FORMAT, "datasets/fixtures-v1");
type Classed = { data_class: string };
let root: string;
beforeEach(() => void (root = scratchDir()));
afterEach(() => removeDir(root));

/** The fixtures again with other data classes: of the manifest, and of the first team of dev. */
function dataset(name: string, manifestClass: string, teamClass: string): string {
  const dir = join(root, name);
  cpSync(FIXTURES, dir, { recursive: true });
  const teams = (split: string): Classed[] => readFileSync(join(FIXTURES, `teams-${split}.jsonl`), "utf8").trimEnd().split("\n").map((line) => JSON.parse(line) as Classed);
  const manifest = { ...(JSON.parse(readFileSync(join(FIXTURES, "manifest.json"), "utf8")) as object), data_class: manifestClass };
  const [first, ...rest] = teams("dev");
  const dev = [{ ...first, data_class: teamClass }, ...rest];
  writeFileSync(join(dir, "manifest.json"), JSON.stringify(manifest));
  writeFileSync(join(dir, "teams-dev.jsonl"), dev.map((team) => `${jcs(team as unknown as Json)}\n`).join(""));
  writeFileSync(join(dir, "hashes.json"), JSON.stringify(hashIndex(manifest as never, { dev: dev as never, validation: teams("validation") as never })));
  return dir;
}

it("refuses a dataset of the private class that is sound in every other way, and stores nothing", async () => {
  const synthetic = dataset("synthetic", "synthetic", "synthetic"); // the control: made the same way
  const hash = verifiedDatasetHash(engine, synthetic, ACTIVE_FORMAT);
  expect(hash).toBe(verifiedDatasetHash(engine, FIXTURES, ACTIVE_FORMAT));
  const run = makeRun(root, 1);
  evaluate(run, "progress", 0, { teams: { evaluation_dataset_hash: hash } });
  const store = new InMemoryObjectStore(runArchiveLayout(RUN_KEY));
  const said: string[] = [];
  const unwanted = (): never => {
    throw new Error("not used here");
  };
  const push = (dir: string): Promise<number> =>
    runArchiveCli(["push-evaluations", "--run-dir", run, "--bucket", BUCKET, "--evaluation-dataset", dir], {
      env: ENV_TOKEN, openStore: () => store, deleteIsDenied: () => Promise.resolve(true), provenance: unwanted, sheetConfig: unwanted, alive: unwanted, syntheticTeams: unwanted, sleep: unwanted,
      syntheticDataset: (at) => verifiedDatasetHash(engine, at, ACTIVE_FORMAT), out: (line) => said.push(line), err: (line) => said.push(line),
    });
  for (const [name, manifestClass, teamClass] of [["manifest", "private", "synthetic"], ["team", "synthetic", "private"], ["both", "private", "private"], ["other", "real", "real"]] as const) {
    const dir = dataset(name, manifestClass, teamClass);
    expect(() => verifiedDatasetHash(engine, dir, ACTIVE_FORMAT), name).toThrow(/data_class/);
    expect(await push(dir), name).toBe(1);
    expect(said.at(-1), name).toContain("evaluation_private");
  }
  expect(store.writes).toEqual([]);
  expect(await push(synthetic)).toBe(0);
});
