// What the results archive tests share: a small run directory laid out as the
// loop leaves one, with real hashes and made-up contents.

import { appendFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { InMemoryObjectStore } from "@areneon/object-store";
import { generationName, readTrainingRunConfig, runConfigHash } from "@areneon/showdown-bridge";
import { runArchiveLayout, sha256Of } from "../src/run-archive.ts";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
export const RUN_KEY = "tiny-run";
export const tinyConfig = (): Record<string, unknown> => JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8")) as Record<string, unknown>;
export const CONFIG_HASH = await runConfigHash(readTrainingRunConfig(tinyConfig()));

export const scratchDir = (): string => mkdtempSync(join(tmpdir(), "run-archive-"));
export const removeDir = (dir: string): void => rmSync(dir, { recursive: true, force: true });
export const newStore = (): InMemoryObjectStore => new InMemoryObjectStore(runArchiveLayout(RUN_KEY));

export function put(dir: string, path: string, content: string | Uint8Array): string {
  mkdirSync(dirname(join(dir, path)), { recursive: true });
  writeFileSync(join(dir, path), content);
  return sha256Of(Buffer.from(content));
}

/** Bytes that do not compress and are the same each time. */
export function noise(length: number, seed: number): Uint8Array {
  let state = seed;
  return Uint8Array.from({ length }, () => (state = (state * 1_103_515_245 + 12_345) & 0x7fffffff) >>> 16);
}

/** Commit a generation as the driver does: its directory with a manifest, two checkpoints, then the metrics. */
export function commit(dir: string, generation: number, { metrics = true } = {}): void {
  const name = generationName(generation);
  const own = `generations/${name}`;
  const files: Record<string, string> = {};
  for (const [path, content] of [
    ["episodes/a.json", `{"episode":${generation}}`],
    ["empty.txt", ""],
    ["stream.jsonl", `{"decision":${generation}}\n`.repeat(200)],
  ] as const) {
    files[path] = put(dir, `${own}/${path}`, content);
  }
  const checkpoints = Object.fromEntries(
    ["battle", "preview"].map((role, at) => {
      const bytes = noise(700, 10 * generation + at + 1);
      const id = sha256Of(bytes);
      put(dir, `checkpoints/${id}.safetensors`, bytes);
      return [role, id];
    }),
  );
  put(dir, `${own}/manifest.json`, JSON.stringify({ generation, run_config_hash: CONFIG_HASH, checkpoints, files }));
  if (metrics) put(dir, `metrics/${name}.json`, `{"generation":${generation}}`);
}

/** A run directory with this many committed generations. */
export function makeRun(root: string, generations: number): string {
  const dir = join(root, "run");
  put(dir, "run-config.json", JSON.stringify(tinyConfig()));
  put(dir, ".lock", "");
  for (let g = 0; g < generations; g += 1) commit(dir, g);
  return dir;
}

export const event = (generation: number): string => `${JSON.stringify({ generation, seq: 0 })}\n`;

/** The watchdog's state of a run, as `areneon_ml.loop.watchdog` writes it. */
export const watchState = (change: object = {}): string =>
  JSON.stringify({ calibrated: false, judged_generation: 0, limits_hash: "b".repeat(64), metrics_missed: 0, plateau: { done: 0, missed: 0, results: [] }, used_seconds: 60, ...change });
export const stopRecord = (change: object = {}): string => JSON.stringify({ cause: "collapse", committed_generations: 1, format: "run-stop/1", generation: 1, limits_hash: "b".repeat(64), used_seconds: 60, ...change });

/** A committed evaluation of a generation beside a run, as `loop progress` leaves it, and a line more in its log of looks. */
export function evaluate(runDir: string, root: string, generation: number): void {
  const name = generationName(generation);
  const files = { "progress.json": put(`${runDir}.${root}`, `${name}/progress.json`, `{"generation":${generation}}`), "games/a-0.json": put(`${runDir}.${root}`, `${name}/games/a-0.json`, '{"log":"x"}') };
  put(`${runDir}.${root}`, `${name}/manifest.json`, JSON.stringify({ files, generation }));
  put(`${runDir}.${root}`, ".lock", "");
  appendFileSync(`${runDir}.${root}.looks.jsonl`, `{"generations":[${generation}]}\n`);
}
