// How well the closed-game sheet sources predict the opponent's real sheet, on the block the policy reads, and the top-k coverage the encoder's `k`
// values are set from (`src/sheet-quality.ts` states every convention). Evaluation-only and descriptive: the real teams are a test oracle here.
//
//   node packages/team-dataset/scripts/sheet-quality.ts [--games 200] [--start 0] [--out FILE] \
//     (--dataset-tarball FILE --dataset-sha256 HEX | --committed)
//
// The games are seeded closed-format battles, random-legal against random-legal, between teams of the DEV split of the published synthetic dataset
// train-md-v1 (a Release asset, held to its pinned SHA-256; the `sheet-quality` workflow downloads it and runs this). `--committed` takes the
// committed `fixtures-v1` instead: a smoke of the command, whose teams another generator drew, never the measurement.
// It prints one JSON object: counts and integer ppm, the identities measured, the commit and (`machine`, this machine at this time) the time a block took.
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { cpus, tmpdir } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { checkScenario, goldenTeamVocabulary, loadEngine, loadMechanicsConfig, resolveFormat } from "@areneon/showdown-bridge";
import { SHEET_K } from "@areneon/opponent-model";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { extractDatasetTarball } from "../src/dataset-tarball.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { ORACLE_RUN_KEY, qualityContext, seededGames } from "../src/prediction-quality.ts";
import { devPool, scoreSheets, sheetQuality, sheetQualityReport, type SheetPoint, UNCUT } from "../src/sheet-quality.ts";

const { values } = parseArgs({ options: { games: { type: "string", default: "200" }, start: { type: "string", default: "0" }, out: { type: "string" }, "dataset-tarball": { type: "string" }, "dataset-sha256": { type: "string" }, committed: { type: "boolean", default: false } }, strict: true });
const whole = (name: "games" | "start", least: number): number => {
  const value = Number(values[name]);
  if (!Number.isInteger(value) || value < least) throw new Error(`--${name} needs an integer of at least ${least}`);
  return value;
};
const [games, start] = [whole("games", 1), whole("start", 0)];
const { "dataset-tarball": tarball, "dataset-sha256": sha256 } = values;
if (values.committed === (tarball !== undefined) || (tarball === undefined) !== (sha256 === undefined)) throw new Error("name the dataset once: --dataset-tarball FILE with --dataset-sha256 HEX, or --committed");

const scratch = mkdtempSync(join(tmpdir(), "sheet-quality-"));
process.on("exit", () => rmSync(scratch, { recursive: true, force: true }));
const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const vocabulary = goldenTeamVocabulary();
const { format_id } = vocabulary;
const dir = tarball === undefined || sha256 === undefined ? join(DATASETS_DIR(format_id), "fixtures-v1") : extractDatasetTarball(tarball, sha256, "train-md-v1", scratch);
const dataset_hash = verifiedDatasetHash(engine, dir, format_id);
const pool = devPool(engine, { format_id, team_dataset: { path: dir, dataset_hash }, generation: { excluded_abilities: [] } });
const context = { engine, vocabulary, reader_sha256: readerSha256(), manifest: resolveFormat(engine, format_id).manifest };
const port = createBeliefFeatures({ ...context, k: UNCUT });
const setup = { engine, sheet: { engine, vocabulary, port, scenario_id: checkScenario(engine, loadMechanicsConfig(format_id)) }, rule: qualityContext(engine, vocabulary).v1 };

const found = sheetQuality();
const times: Record<SheetPoint, number[]> = { preview: [], "turn-1": [], "turn-3": [], "turn-5": [] };
for (const game of await seededGames(engine, format_id, pool, start, games)) scoreSheets(setup, game, found, (point, ms) => void times[point].push(ms));
const at = (list: number[], share: number): number => Math.round((list[Math.min(list.length - 1, Math.floor(list.length * share))] ?? 0) * 1000);
const block_us = Object.fromEntries(Object.entries(times).map(([point, list]) => [point, (list.sort((a, b) => a - b), { n: list.length, median: at(list, 0.5), p99: at(list, 0.99) })]));
const result = {
  set: { games: "seeded closed-format battles, random-legal against random-legal", run_key: ORACLE_RUN_KEY, start, count: games, dataset: tarball === undefined ? "fixtures-v1" : "train-md-v1", dataset_hash, split: "dev", teams: pool.teams.length },
  commit: execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim(),
  // The identity and hashes of the belief measured; `features_hash_today` is the source the run configs name while the encoder's k values stay `k_today`.
  identity: { belief_identity_hash: port.identity_hash, prior_hash: port.prior_hash, belief_config_hash: port.belief_config_hash, k_today: SHEET_K, features_hash_today: createBeliefFeatures(context).features_hash },
  ...sheetQualityReport(found),
  machine: { node: process.version, cpus: cpus().length, model: cpus()[0]?.model, block_us },
};
const text = JSON.stringify(result, null, 2);
if (values.out !== undefined) writeFileSync(values.out, `${text}\n`);
console.log(text);
