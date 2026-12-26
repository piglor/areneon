// Not shipped. The cost gate of the belief as the opponent sheet source (ADR-027 section 8): the belief's cost per request (median,
// p95, p99), in the closed regime and in the open one, and the loader's extra time per generation, on the stored Episodes of a run's
// generation. The declared caps are p99 <= 200 ms per request and <= 25% more load-phase time; above a cap the closed share is
// lowered or `k` reduced, each a new identity.
//
//   node packages/team-dataset/scripts/sheet-cost.ts --run-dir RUN --generation N [--episodes M] [--repeats R]
//
//  - RUN holds `run-config.json` and `generations/gNNNNNN/{league-run.json, episodes/}` (a mixed-regime run gives both regimes; a
//    closed-only run the closed one).
//  - The per-request figures time `sheetForChannel` over every decision of the generation's own Episodes (one builder per Episode, as
//    the loader has, one belief port for the whole pass, so the port's memo works as it does in a generation); the load figures time
//    `loadTrainingSet` over the same Episodes in three ways: without the sheet, with the blocks the games saved while they were played
//    (what a run does) and with every block rebuilt (what a run does for a game whose saved blocks are missing; a fresh belief port every
//    repeat, so no repeat profits from a warm memo), `R` repeats each (median), the order changing with the repeat. The Episodes are the first M of the generation's
//    sorted files, spread evenly.
//  - One thread. The figures are a measurement of one machine at one moment, printed with its model, cores and load: run it on an
//    idle machine. It prints one JSON line with the verdict against the caps.
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { cpus, loadavg, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type Engine, type Episode, decisionObservations, episodeHash, interimPoolSource, loadEngine, readTrainingRunConfig, resolveFormat, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createSheetBuilder, sheetForChannel, type SheetSetup } from "../../showdown-bridge/src/belief-features.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import type { TrainingPool } from "../../showdown-bridge/src/league-generation.ts";
import { loadMechanicsConfig } from "../../showdown-bridge/src/mechanics-config.ts";
import { checkScenario } from "../../showdown-bridge/src/mechanics-scenario.ts";
import { nodeSha256 } from "../../showdown-bridge/src/player-channel.ts";
import { SheetClock } from "../../showdown-bridge/src/sheet-clock.ts";
import { readSheetBlocks, writePlaySheets } from "../../showdown-bridge/src/sheet-recompute.ts";
import type { SheetRegime } from "../../showdown-bridge/src/sheet-regimes.ts";
import { sheetRegimeOf } from "../../showdown-bridge/src/team-sheet-binding.ts";
import { loadTrainingSet } from "../../showdown-bridge/src/training-loader.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { datasetPoolSource } from "../src/loop-pool.ts";

/** The declared caps (ADR-027 section 8). */
export const SHEET_COST_CAPS = { p99_ms: 200, extra_load_pct: 25 } as const;

export interface Percentiles {
  readonly n: number;
  readonly median_ms: number;
  readonly p95_ms: number;
  readonly p99_ms: number;
  readonly max_ms: number;
}

/** Nearest-rank percentiles of a list of durations in milliseconds (all zero for none). */
export function percentiles(ms: readonly number[]): Percentiles {
  if (ms.length === 0) return { n: 0, median_ms: 0, p95_ms: 0, p99_ms: 0, max_ms: 0 };
  const sorted = [...ms].sort((a, b) => a - b);
  const at = (p: number): number => sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))] as number;
  return { n: sorted.length, median_ms: at(0.5), p95_ms: at(0.95), p99_ms: at(0.99), max_ms: sorted[sorted.length - 1] as number };
}

export interface SheetCostInput {
  readonly engine: Engine;
  readonly config: TrainingRunConfig;
  /** The pair's policy id: the Episodes it played are the ones measured. */
  readonly policy_id: string;
  readonly episodes: readonly Episode[];
  readonly known_synthetic: TrainingPool["known_synthetic"];
  /** A fresh belief setup (its own port and memo) on every call. */
  readonly makeSetup: () => SheetSetup;
  /** Load-phase repeats of each arm (default 3). */
  readonly repeats?: number;
}

export interface LoadCost {
  readonly ms: number;
  readonly extra_pct: number;
  /** The Episodes whose blocks the loader built again: of `saved`, those whose saved file it could not use. */
  readonly rebuilt_episodes: number;
}

export interface SheetCostReport {
  readonly machine: { readonly model: string | undefined; readonly logical_cpus: number; readonly loadavg_at_start: number[] };
  readonly pin: string;
  readonly belief_features_hash: string;
  readonly episodes: number;
  readonly requests: { readonly open: Percentiles; readonly closed: Percentiles; readonly all: Percentiles };
  /** Of these requests, the ones the belief refused: such a block is quick to make, so many of them would understate the cost. */
  readonly refused: number;
  /** `saved`: with the blocks saved at play time, as a run loads; `rebuilt`: with every block built again. */
  readonly load: { readonly repeats: number; readonly examples: number; readonly without_ms: number; readonly saved: LoadCost; readonly rebuilt: LoadCost };
  readonly caps: typeof SHEET_COST_CAPS;
  readonly within_caps: { readonly p99: boolean; readonly load_saved: boolean; readonly load_rebuilt: boolean };
}

const now = (): number => Number(process.hrtime.bigint()) / 1e6;
const median = (xs: readonly number[]): number => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)] as number;

/** Measure the belief's cost per request and the loader's extra time on `input.episodes`. */
export async function measureSheetCost(input: SheetCostInput): Promise<SheetCostReport> {
  const { engine, config, policy_id, known_synthetic } = input;
  const repeats = input.repeats ?? 3;
  const own = input.episodes.filter((episode) => episode.provenance.behaviour_policy_id === policy_id);
  const formats = config.sheet_regimes === undefined ? undefined : [config.format_id, config.sheet_regimes.open_format];
  const loadInput = { episodes: own, evaluation_manifests: [], known_synthetic, behaviour_policy_id: policy_id, ...(formats === undefined ? {} : { formats }) };
  const start = { model: cpus()[0]?.model, logical_cpus: cpus().length, loadavg_at_start: loadavg().map((x) => Math.round(x * 100) / 100) };

  const setup = input.makeSetup();
  const source = setup.port.features_hash;
  const saved = mkdtempSync(join(tmpdir(), "sheet-cost-"));
  try {
    // The cost of one request: the block of every decision, by the regime of the Episode's format. The blocks are saved as a game process saves them.
    const timed: Record<SheetRegime, number[]> = { open: [], closed: [] };
    let refused = 0;
    for (const episode of own) {
      const { showdown_commit, format_id } = episode.provenance.manifest;
      const regime: SheetRegime = formats === undefined ? "closed" : sheetRegimeOf(showdown_commit, format_id);
      const builder = createSheetBuilder(setup, regime);
      const played = new Map<number, ReturnType<typeof sheetForChannel>>();
      for (const observation of await decisionObservations(episode)) {
        const t0 = now();
        const block = sheetForChannel(builder, { player: observation.player, lines: observation.log, team: episode.team.team });
        timed[regime].push(now() - t0);
        played.set(observation.identity.request_seq, block);
      }
      refused += builder.counts().refused;
      if (!(await writePlaySheets(source, episode, await episodeHash(episode, nodeSha256), played, saved))) throw new Error("an Episode's blocks could not be saved: they do not cover its decisions");
    }

    // The load phase, the same Episodes three ways, in turn.
    const arms = { without: [] as number[], saved: [] as number[], rebuilt: [] as number[] };
    const clocks = { saved: new SheetClock(), rebuilt: new SheetClock() };
    let examples = 0;
    const names = ["without", "saved", "rebuilt"] as const;
    // Untimed first: the process's first load is slower than the later ones. Then the order moves on by one in every repeat.
    await loadTrainingSet(loadInput);
    for (let repeat = 0; repeat < repeats; repeat++) {
      const sheets = { without: undefined, saved: { ...input.makeSetup(), precomputed: readSheetBlocks(source, saved), clock: clocks.saved }, rebuilt: { ...input.makeSetup(), clock: clocks.rebuilt } };
      for (const arm of names.map((_, i) => names[(i + repeat) % names.length] as (typeof names)[number])) {
        const sheet = sheets[arm];
        const t0 = now();
        examples = (await loadTrainingSet({ ...loadInput, ...(sheet === undefined ? {} : { sheet }) })).set.examples;
        arms[arm].push(now() - t0);
      }
    }
    const without_ms = median(arms.without);
    const cost = (arm: "saved" | "rebuilt"): LoadCost => ({
      ms: median(arms[arm]),
      extra_pct: Math.round(10_000 * (median(arms[arm]) / without_ms - 1)) / 100,
      rebuilt_episodes: clocks[arm].figures().rebuilt_episodes / repeats, // the same ones in every repeat
    });
    const load = { repeats, examples, without_ms, saved: cost("saved"), rebuilt: cost("rebuilt") };
    const all = percentiles([...timed.open, ...timed.closed]);
    return {
      machine: start,
      pin: engine.commit,
      belief_features_hash: source,
      episodes: own.length,
      requests: { open: percentiles(timed.open), closed: percentiles(timed.closed), all },
      refused,
      load,
      caps: SHEET_COST_CAPS,
      within_caps: {
        p99: all.p99_ms <= SHEET_COST_CAPS.p99_ms,
        load_saved: load.saved.extra_pct <= SHEET_COST_CAPS.extra_load_pct,
        load_rebuilt: load.rebuilt.extra_pct <= SHEET_COST_CAPS.extra_load_pct,
      },
    };
  } finally {
    rmSync(saved, { recursive: true, force: true });
  }
}

/** The command: reads a stored generation, measures it and prints one JSON line. */
export async function runSheetCost(argv: readonly string[], print: (line: string) => void = console.log): Promise<void> {
  const arg = (name: string): string | undefined => (argv.includes(`--${name}`) ? argv[argv.indexOf(`--${name}`) + 1] : undefined);
  const num = (name: string, fallback: number): number => {
    const value = arg(name);
    if (value === undefined) return fallback;
    if (!/^[0-9]+$/.test(value)) throw new Error(`--${name} needs a non-negative integer`);
    return Number(value);
  };
  const runDir = arg("run-dir");
  const generation = num("generation", -1);
  if (runDir === undefined || generation < 0) throw new Error("usage: sheet-cost.ts --run-dir RUN --generation N [--episodes M] [--repeats R]");
  const json = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));
  const config = readTrainingRunConfig(json(join(runDir, "run-config.json")));
  if (config.format_id !== GOLDEN_FORMAT) throw new Error(`the belief has a vocabulary for ${GOLDEN_FORMAT} only, not ${config.format_id}`);
  const dir = join(runDir, "generations", `g${String(generation).padStart(6, "0")}`);
  const policy_id = (json(join(dir, "league-run.json")) as { pair_policy_id: string }).pair_policy_id;
  const files = readdirSync(join(dir, "episodes")).filter((name) => name.endsWith(".json")).sort();
  const wanted = Math.min(num("episodes", 40), files.length);
  const episodes = Array.from({ length: wanted }, (_, k) => json(join(dir, "episodes", files[Math.floor((k * files.length) / wanted)] as string)) as Episode);
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const vocabulary = goldenTeamVocabulary();
  const manifest = resolveFormat(engine, config.format_id).manifest;
  const scenario_id = checkScenario(engine, loadMechanicsConfig(config.format_id));
  const makeSetup = (): SheetSetup => ({ engine, vocabulary, port: createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest }), scenario_id });
  // The pool the run played with (its team dataset, when it names one): the loader takes a synthetic team only from there.
  const pool = datasetPoolSource(interimPoolSource)(engine, config);
  const report = await measureSheetCost({ engine, config, policy_id, episodes, known_synthetic: pool.known_synthetic, makeSetup, repeats: num("repeats", 3) });
  print(JSON.stringify({ run_dir_generation: generation, ...report }));
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await runSheetCost(process.argv.slice(2));
