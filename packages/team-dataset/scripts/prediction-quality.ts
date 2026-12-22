// Prediction quality of the opponent model's belief against the opponent's real sets (ADR-025 section 13,
// descriptive measures; evaluation-only: the real teams are read here as an oracle, no actor imports this).
//
//   node packages/team-dataset/scripts/prediction-quality.ts [--games 30] [--start 0] [--out FILE] [--prior closed-sheet|baseline]
//
// By default it measures the world belief over the prior the closed-sheet belief record names (mixture-r-v1), on the dev and training
// teams of the published synthetic dataset train-md-v1, which that generator drew. The opponent sheet block the policy reads, on the dev
// split alone, is measured by `sheet-quality.ts`. The dataset is a Release asset and is never
// committed: download it, then name the file and its pinned SHA-256 (the values the native-campaign workflow pins):
//   gh release download dataset-train-md-v1-4424e6a854a5 --pattern train-md-v1.tar.gz --dir DIR
//   node packages/team-dataset/scripts/prediction-quality.ts --dataset-tarball DIR/train-md-v1.tar.gz --dataset-sha256 d51d573e701d94f92d570dddc6f266c32960a3083bb4c6e9796f7091b064bc48
// `--prior baseline` is the reference: the scripted damage-aware@v2 baseline's own prior (uniform-v1) on the dev split of the committed
// `fixtures-v1` (uniform draws); it needs no download.
//
// The games are seeded A1 battles, random-legal against random-legal, on the teams chosen above, games `start` to `start + games - 1` of the
// run key `prediction-quality-1`; both teams and both channels are recorded.
// It prints one JSON object of counts and integer ppm (top-1 accuracy, log-loss in micro-nats, a reliability
// table, the joint-consistency rate) with the identity hashes, the commit and the machine's load. Figures of one
// machine at one time; descriptive only, never a gate.
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { cpus, loadavg } from "node:os";
import { loadEngine } from "@areneon/showdown-bridge";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { extractDatasetTarball } from "../src/dataset-tarball.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { ORACLE_RUN_KEY, accumulator, oracleGames, qualityContext, report, scoreGame } from "../src/prediction-quality.ts";

const flag = (name: string, fallback: number, least = 1): number => {
  const at = process.argv.indexOf(`--${name}`);
  if (at < 0) return fallback;
  const value = Number(process.argv[at + 1]);
  if (!Number.isInteger(value) || value < least) throw new Error(`--${name} needs an integer of at least ${least}`);
  return value;
};
const games = flag("games", 30);
const start = flag("start", 0, 0);
const out = process.argv.indexOf("--out") >= 0 ? process.argv[process.argv.indexOf("--out") + 1] : undefined;

const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const priorFlag = process.argv.indexOf("--prior") >= 0 ? process.argv[process.argv.indexOf("--prior") + 1] : "closed-sheet";
if (priorFlag !== "closed-sheet" && priorFlag !== "baseline") throw new Error("--prior is closed-sheet or baseline");
const arg = (name: string): string | undefined => (process.argv.indexOf(`--${name}`) >= 0 ? process.argv[process.argv.indexOf(`--${name}`) + 1] : undefined);
const scratch = mkdtempSync(join(tmpdir(), "prediction-quality-"));
process.on("exit", () => rmSync(scratch, { recursive: true, force: true }));
let datasetDir = join(DATASETS_DIR(GOLDEN_FORMAT), "fixtures-v1");
if (priorFlag === "closed-sheet") {
  const tarball = arg("dataset-tarball");
  const sha = arg("dataset-sha256");
  if (tarball === undefined || sha === undefined) throw new Error("--prior closed-sheet needs --dataset-tarball FILE and --dataset-sha256 HEX (the published train-md-v1; see the header)");
  datasetDir = extractDatasetTarball(tarball, sha, "train-md-v1", scratch);
}
const dataset = datasetDir.slice(datasetDir.lastIndexOf("/") + 1);
const ctx = qualityContext(engine, goldenTeamVocabulary(), priorFlag);
const recorded = await oracleGames(engine, GOLDEN_FORMAT, start, games, 40, undefined, datasetDir);
const acc = accumulator();
const began = performance.now();
for (const game of recorded) scoreGame(ctx, game, acc);
const result = {
  set: { source: `seeded random-legal vs random-legal on the ${priorFlag === "baseline" ? "dev split" : "dev and training teams"} of ${dataset}, run key ${ORACLE_RUN_KEY}`, prior: priorFlag, dataset, dataset_hash: verifiedDatasetHash(engine, datasetDir, GOLDEN_FORMAT), start, games, worlds_per_request: ctx.worlds },
  commit: execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim(),
  identity: { belief_identity_hash: ctx.port.identity_hash, prior_hash: ctx.port.prior_hash, belief_config_hash: ctx.port.belief_config_hash },
  machine: { node: process.version, cpus: cpus().length, model: cpus()[0]?.model, loadavg: loadavg(), elapsed_s: Math.round((performance.now() - began) / 1000) },
  ...report(acc),
};
const text = JSON.stringify(result, null, 2);
if (out !== undefined) writeFileSync(out, `${text}\n`);
console.log(text);
