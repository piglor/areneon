// The command of the engine-swap arms (`scripts/engine-arm.ts`): play a plan of fresh battles on one engine and leave an ArmReport (and,
// with --games-out, one digest line per game) for `throughput-bench.ts run --arm command`.
//
//   engine-arm.ts --engine showdown|native --fork-commit SHA --games N [--start 0] [--max-turns 100] [--concurrency 32] [--dataset DIR]
//                 --report FILE [--games-out FILE] [--native-python PY --native-data DIR --native-module DIR --fork-commit SHA]
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { freshSeed } from "@areneon/differential";
import { DEFAULT_NATIVE_THREADS, NATIVE_BATTLE_FORMAT, nativeBattleBackend, nativeServerCommand } from "@areneon/native-engine-bridge";
import type { BattleBackend } from "@areneon/differential/battle";
import { type Engine, type GenerationTeamPool, loadEngine, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { poolHash } from "./differential-battle.ts";
import { DATASETS_DIR } from "./fixtures.ts";
import { readPoolDetail } from "./loop-pool.ts";
import { type EngineArmKind, engineArmReport, type GameResult, plannedGame, playOnBackend, playShowdownGame } from "./native-engine-arm.ts";
import tiny from "../../../fixtures/contracts/v1/training-run-config/valid/tiny.json" with { type: "json" };

const FORMAT = ACTIVE_FORMAT;
const OPTIONS = {
  engine: { type: "string" },
  games: { type: "string" },
  start: { type: "string", default: "0" },
  "max-turns": { type: "string", default: "100" },
  concurrency: { type: "string", default: "32" },
  dataset: { type: "string" },
  report: { type: "string" },
  "games-out": { type: "string" },
  "native-python": { type: "string" },
  "native-data": { type: "string" },
  "native-module": { type: "string" },
  "fork-commit": { type: "string" },
  "native-start-ms": { type: "string", default: "30000" },
  "native-threads": { type: "string", default: String(DEFAULT_NATIVE_THREADS) },
} as const;

/**
 * The loop's own pool over a verified dataset (default the committed fixtures: dev and training splits, never validation), with the hash
 * of the dataset it read (one `readDataset`), and how many of its teams the config's `excluded_abilities` (tiny.json's, e.g. Illusion) keep out.
 */
export function armPoolDetail(engine: Engine, dataset?: string): { pool: GenerationTeamPool; dataset_hash: string; excluded_teams: number; excluded_abilities: string[] } {
  const source = dataset ?? join(DATASETS_DIR(FORMAT), "fixtures-v1");
  // The hash in the config is never read: `readPoolDetail` computes it from the dataset it verified.
  const config = readTrainingRunConfig({ ...structuredClone(tiny), format_id: ACTIVE_FORMAT, team_dataset: { path: source, dataset_hash: "0".repeat(64) } });
  const detail = readPoolDetail(engine, config, source);
  return { pool: detail.pool, dataset_hash: detail.dataset_hash, excluded_teams: detail.records_before - detail.pool.hashes.length, excluded_abilities: [...config.generation.excluded_abilities].sort() };
}

export const armPool = (engine: Engine, dataset?: string): GenerationTeamPool => armPoolDetail(engine, dataset).pool;

/** The engine threads a run gets unless it says otherwise (always set: `RAYON_NUM_THREADS`). */
export const NATIVE_THREADS_DEFAULT = OPTIONS["native-threads"].default;

/** Which team pool a campaign draws its battles from (#1607): the committed fixtures, or a verified dataset directory (dev and training splits only). */
export type PoolSpec = { kind: "fixtures" } | { kind: "dataset"; dir: string };

export class PoolSpecError extends Error {
  override name = "PoolSpecError";
}

/** `--pool fixtures` (the default) or `--pool dataset:<dir>`; anything else is refused. */
export function parsePoolSpec(spec: string | undefined): PoolSpec {
  if (spec === undefined || spec === "fixtures") return { kind: "fixtures" };
  if (spec.startsWith("dataset:") && spec.length > "dataset:".length) return { kind: "dataset", dir: spec.slice("dataset:".length) };
  throw new PoolSpecError("--pool is fixtures or dataset:<directory of a verified dataset>");
}

export class ArmUsageError extends Error {
  override name = "ArmUsageError";
}

const count = (name: string, text: string | undefined, min: number): number => {
  const value = Number(text);
  if (text === undefined || !/^\d+$/.test(text) || value < min || !Number.isSafeInteger(value)) throw new ArmUsageError(`--${name} must be an integer of at least ${min}`);
  return value;
};

/** Run the arm; the arm's report is written to `--report`. */
export async function runEngineArm(argv: readonly string[], repoRoot: string, seams: { native?: (engine: Engine) => BattleBackend & { close(): void; counts: { server_ms: number }; closeAndWait?: () => Promise<void> } } = {}): Promise<{ results: GameResult[] }> {
  let values: ReturnType<typeof parseArgs<{ options: typeof OPTIONS }>>["values"];
  try {
    values = parseArgs({ args: [...argv], options: OPTIONS }).values;
  } catch (error) {
    throw new ArmUsageError((error as Error).message);
  }
  const kind = values.engine as EngineArmKind;
  if (kind !== "showdown" && kind !== "native") throw new ArmUsageError("--engine is showdown or native");
  const games = count("games", values.games, 1);
  const start = count("start", values.start, 0);
  const maxTurns = count("max-turns", values["max-turns"], 1);
  const concurrency = count("concurrency", values.concurrency, 1);
  if (values.report === undefined) throw new ArmUsageError("--report is required");
  const fork = values["fork-commit"];
  if (fork === undefined || !/^[0-9a-f]{40}$/.test(fork)) throw new ArmUsageError("--fork-commit is required: 40 lower-case hex digits (it names the plan of both arms)");
  const t0 = performance.now();
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const pool = armPool(engine, values.dataset);
  // Both arms draw the same plan: the seed is the fresh seed of the native backend version, so both arms are given the fork commit.
  const seed = freshSeed({ backend_commit: fork, backend_format: NATIVE_BATTLE_FORMAT });
  const plan = Array.from({ length: games }, (_, i) => plannedGame(seed, pool, start + i));
  let server_ms: number | undefined;
  let results: GameResult[];
  let loadMs: number;
  let playMs: number;
  if (kind === "showdown") {
    loadMs = performance.now() - t0;
    const t1 = performance.now();
    results = [];
    for (const game of plan) results.push(await playShowdownGame(engine, FORMAT, game, maxTurns));
    playMs = performance.now() - t1;
  } else {
    const python = values["native-python"];
    const data = values["native-data"];
    const mod = values["native-module"];
    if (seams.native === undefined && (python === undefined || data === undefined || mod === undefined)) throw new ArmUsageError("the native arm needs --native-python, --native-data and --native-module");
    const backend =
      seams.native?.(engine) ??
      nativeBattleBackend(engine, {
        command: nativeServerCommand({ repoRoot, python: python as string, module: mod as string, data: data as string, format: FORMAT, threads: count("native-threads", values["native-threads"], 1) }),
        backend_commit: fork,
        judge: "none",
        start_ms: count("native-start-ms", values["native-start-ms"], 1),
      });
    try {
      // The server starts with the first request: start it before the clock of the play so its start-up is a warm-up phase.
      playOnBackend(backend, FORMAT, plan.slice(0, 1), maxTurns, 1);
      loadMs = performance.now() - t0;
      const t1 = performance.now();
      results = playOnBackend(backend, FORMAT, plan, maxTurns, concurrency);
      playMs = performance.now() - t1;
      server_ms = backend.counts.server_ms;
    } finally {
      // The server's CPU reaches the arm's process tree only when the server has been reaped: wait for it before the arm ends.
      await (backend.closeAndWait?.() ?? backend.close());
    }
  }
  const report = engineArmReport({
    kind,
    games: plan,
    results,
    pool_id: "fixtures-v1",
    pool_hash: poolHash(pool),
    max_turns: maxTurns,
    concurrency,
    phases: [
      { name: "start", kind: "warmup", wall_ms: Math.round(loadMs) },
      { name: "play", kind: "play", wall_ms: Math.round(playMs) },
    ],
    ...(server_ms === undefined ? {} : { server_ms }),
  });
  writeFileSync(values.report, `${JSON.stringify(report)}\n`);
  if (values["games-out"] !== undefined) writeFileSync(values["games-out"], results.map((r) => JSON.stringify(r)).join("\n") + "\n");
  return { results };
}
