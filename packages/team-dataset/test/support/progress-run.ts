// Shared by the progress evaluation tests that drive the real policy worker (progress*.python.test.ts): the tiny one-generation run
// they all evaluate, made once per test file in its beforeAll. Each file has its own run directory, so the files run on separate
// workers at once and none reads what another wrote.
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe } from "vitest";
import { verifiedDatasetHash } from "../../src/dataset-hash.ts";
import { DATASETS_DIR } from "../../src/fixtures.ts";
import { engine, FORMAT } from "../support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

export const ROOT = fileURLToPath(new URL("../../../../", import.meta.url));
export const PYTHON = join(ROOT, ".venv/bin/python");
export const DATA = join(ROOT, "fixtures/showdown", FORMAT, "engine-data.json");
export const DATA2 = join(ROOT, "fixtures/showdown", FORMAT, "engine-data-2.json");
export const SOURCE = join(DATASETS_DIR(FORMAT), "fixtures-v1");
export const env = { ...(process.env.SHOWDOWN_DIR ? { SHOWDOWN_DIR: process.env.SHOWDOWN_DIR } : {}) };

export const loop = (...args: string[]): string => execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", ...args], { encoding: "utf8", env, cwd: ROOT });
export const gen = (n: number): string => `g${String(n).padStart(6, "0")}`;
export const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;
export const tree = (dir: string, prefix = ""): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? tree(join(dir, e.name), `${prefix}${e.name}/`) : [`${prefix}${e.name}`]));

export interface ProgressRun {
  dir: string;
  runDir: string;
  configFile: string;
}

export interface ProgressPrinted {
  generations: { generation: number; skipped: boolean; wall_ms?: Record<string, number>; matches: { match_id: string }[] }[];
  progress_dir: string;
}

/** The `progress` command on the run, as the tests call it (`--games 4 --record-games 2 --anchor-games 4`). */
export const progressOf =
  (run: ProgressRun) =>
  (progressDir: string, ...more: string[]): ProgressPrinted =>
    JSON.parse(loop("progress", "--run-dir", run.runDir, "--engine-data", DATA, "--games", "4", "--record-games", "2", "--anchor-games", "4", "--progress-dir", progressDir, "--node", process.execPath, "--worker-python", PYTHON, ...more));

/** A describe block whose tests share the tiny one-generation run made in its beforeAll; skipped without the Python environment. */
export function describeProgress(title: string, define: (run: ProgressRun, progress: ReturnType<typeof progressOf>) => void): void {
  describe.skipIf(!existsSync(PYTHON) && process.env.ARENEON_REQUIRE_PYTHON_WORKER !== "1")(title, () => {
    const run: ProgressRun = { dir: "", runDir: "", configFile: "" };
    beforeAll(() => {
      run.dir = mkdtempSync(join(tmpdir(), "areneon-progress-"));
      run.runDir = join(run.dir, "run");
      const tiny = activeFormatSample(json<Record<string, unknown>>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
      run.configFile = join(run.dir, "config.json");
      writeFileSync(run.configFile, JSON.stringify({ ...tiny, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } }));
      loop("run", "--config", run.configFile, "--run-dir", run.runDir, "--engine-data", DATA, "--generations", "1", "--node", process.execPath, "--worker-python", PYTHON);
    }, 240_000);
    afterAll(() => rmSync(run.dir, { recursive: true, force: true }));
    define(run, progressOf(run));
  });
}
