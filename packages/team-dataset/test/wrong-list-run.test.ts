// A throwaway check, never merged: real training rounds (`areneon_ml.loop run`, one committed generation each) on the present native engine, with teams that
// reach a forced switch while the partner's switch waits, where this engine offers a wrong list. Rounds are played with one seed key after the other until
// a committed one had such a game and one had a refused choice; every round's outcome is written down.
import { execFileSync, spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, activeFormatSample, CANDIDATE_RULE, decisionWaiting, type Engine, engineDataPath, loadEngine, type PokemonSet, readEpisode, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { expect, it } from "vitest";
import { GOLDEN_FORMAT } from "../../showdown-bridge/src/golden.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { readRefusedGame } from "../src/refused-games.ts";
import { writeAimedDataset } from "./aimed-dataset.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const env = (name: string): string => {
  const value = process.env[name];
  if (value === undefined || value === "") throw new Error(`${name} is needed`);
  return value;
};
const ROUNDS = Number(process.env.WRONG_LIST_ROUNDS ?? "20");
const GAMES = 10;
const FIRST = "g000001";

const mon = (species: string, ability: string, moves: string[], hp = 0): PokemonSet =>
  ({ name: species, species, item: "", ability, moves, nature: "Hardy", gender: "", evs: { hp, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 }) as PokemonSet;
const team = (hp: number): PokemonSet[] => [
  mon("Golisopod", "Emergency Exit", ["Spikes"], hp),
  mon("Garchomp", "Rough Skin", ["Stealth Rock", "Spikes"]),
  mon("Gliscor", "Sand Veil", ["Stealth Rock", "Spikes"]),
  mon("Skarmory", "Sturdy", ["Stealth Rock", "Spikes"]),
  mon("Excadrill", "Sand Rush", ["Stealth Rock"]),
  mon("Forretress", "Sturdy", ["Stealth Rock", "Spikes"]),
];
const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;

/** The Episodes of a committed round, and what they say of the forced switches with a waiting partner. */
async function episodesOf(engine: Engine, dir: string, known_synthetic: ReadonlySet<string>, seeds: ReadonlyMap<string, number>): Promise<Record<string, unknown>[]> {
  const found: Record<string, unknown>[] = [];
  for (const name of readdirSync(join(dir, "episodes")).filter((n) => n.endsWith(".json"))) {
    const text = readFileSync(join(dir, "episodes", name), "utf8");
    const episode = await readEpisode(JSON.parse(text), { known_synthetic: known_synthetic as Set<string>, engine });
    const waiting = decisionWaiting(episode);
    const game = [...seeds].find(([seed]) => text.includes(JSON.stringify(seed)))?.[1] ?? null;
    found.push({ name, player: episode.player, waiting: waiting.size, candidate_rule: episode.provenance.candidate_rule ?? null, refused_game: game });
    expect(episode.provenance.candidate_rule, name).toBe(waiting.size === 0 ? undefined : CANDIDATE_RULE);
  }
  return found;
}

it("a real round with a wrong list is committed, with the game played on Showdown and its record kept", async () => {
  const [python, loopPy, data, worker, ledgerPath, out] = ["ARENEON_WAVE_HOST_PYTHON", "ARENEON_LOOP_PY_PATH", "ARENEON_NINJASK_DATA", "ARENEON_WAVE_WORKER", "ARENEON_NATIVE_LEDGER", "WRONG_LIST_OUT"].map(env) as [string, string, string, string, string, string];
  const engine = loadEngine();
  const engineData = engineDataPath(GOLDEN_FORMAT);
  const ledger = readAdmissionLines(readFileSync(ledgerPath, "utf8"), { showdown_commit: engine.commit });
  mkdirSync(out, { recursive: true });
  const dataset = join(out, "teams");
  writeAimedDataset(engine, ACTIVE_FORMAT, dataset, { dev: [team(0), team(4), team(12), team(20)], validation: [team(32)] });
  const tiny = activeFormatSample(json<{ generation: Record<string, unknown>; seeds: Record<string, unknown> }>(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"));
  const rounds: Record<string, unknown>[] = [];
  const causes = new Set<string>();
  for (let round = 1; round <= ROUNDS && causes.size < 2; round += 1) {
    const dir = join(out, `round-${round}`);
    mkdirSync(dir);
    const config = {
      ...tiny,
      seeds: { ...tiny.seeds, run_key: `wrong-list-${round}` },
      ...(ledger.tier === "provisional" ? { experiment_arm: true } : {}),
      team_dataset: { path: dataset, dataset_hash: verifiedDatasetHash(engine, dataset, ACTIVE_FORMAT) },
      generation: { ...tiny.generation, games: GAMES, max_turns: 100, backends: [{ kind: "battle-native", backend_format: ledger.backend.backend_format, backend_commit: ledger.backend.backend_commit, admission_hash: admissionHash(ledger), routing_format: 2, tier: ledger.tier }] },
    };
    const configPath = join(dir, "config.json");
    writeFileSync(configPath, JSON.stringify(config));
    const runDir = join(dir, "run");
    const service = ["env", `PYTHONPATH=${loopPy}`, python, "-m", "areneon_ml.native_play.service", "--worker-bin", worker, "--dex", `${data}/format/${ACTIVE_FORMAT}.json`, "--root", ROOT, "--engine-data", engineData, "--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4"];
    const played = spawnSync(
      python,
      ["-I", "-m", "areneon_ml.loop", "run", "--config", configPath, "--run-dir", runDir, "--engine-data", engineData, "--generations", "1", "--node", process.execPath, "--worker-python", python, "--backend-ledger", ledgerPath, "--native-wave", "--native-workers", "1", "--native-threads", "2"],
      { cwd: ROOT, env: { ...process.env, ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(service) }, encoding: "utf8", maxBuffer: 1 << 28 },
    );
    const log = `${played.stdout}\n--- stderr\n${played.stderr}`;
    writeFileSync(join(dir, "loop.log"), log);
    const committed = played.status === 0;
    const generation = join(runDir, "generations", FIRST);
    const kept = join(generation, "refused-games");
    const files = existsSync(kept) ? readdirSync(kept) : [];
    const records = files.map((name) => readRefusedGame(readFileSync(join(kept, name), "utf8")));
    const told: Record<string, unknown> = {
      round,
      committed,
      alerts: log.split("\n").filter((line) => line.includes("ALERT native play")),
      records: records.map(({ game, cause, attempt, at }) => ({ game, cause, attempt, at: at.map((one) => ({ ...one, native: one.native.length, showdown: one.showdown?.length ?? null })) })),
    };
    rounds.push(told);
    if (!committed) told.error = played.stderr.trim().split("\n").slice(-3);
    if (committed && files.length > 0) {
      for (const { cause } of records) causes.add(cause);
      const { known_synthetic } = datasetTeamPool(engine, readTrainingRunConfig(config) as never);
      const games = json<{ games: { game: number; engine?: string }[] }>(generation, "generation.json").games;
      told.engines = games.map(({ game, engine: by }) => `${game}:${by ?? "showdown"}`);
      told.episodes = await episodesOf(engine, generation, known_synthetic, new Map(records.map(({ seed, game }) => [seed, game])));
      const named = readdirSync(generation).filter((name) => name.endsWith(".json") && files.every((file) => readFileSync(join(generation, name), "utf8").includes(file)));
      told.named_in = named;
      told.counted = JSON.parse(
        execFileSync(python, ["-c", "import json,sys\nfrom dataclasses import asdict\nfrom pathlib import Path\nfrom areneon_ml.loop import refused_games as r\np=Path(sys.argv[1])\nprint(json.dumps({**asdict(r.count(p)),'native_games':r.native_games(p)}))", generation], { cwd: ROOT, encoding: "utf8" }),
      ) as unknown;
      told.replay = files.map((name) => {
        const again = spawnSync(process.execPath, ["packages/team-dataset/scripts/replay-refused-game.ts", join(kept, name)], { cwd: ROOT, encoding: "utf8" });
        return { exit: again.status, text: `${again.stdout}${again.stderr}`.trim().split("\n") };
      });
      cpSync(kept, join(out, "kept", `round-${round}`), { recursive: true });
      for (const record of records) if (record.cause === "candidate_list") expect(games.find(({ game }) => game === record.game)?.engine ?? "showdown").toBe("showdown");
    }
    writeFileSync(join(out, "rounds.json"), `${JSON.stringify(rounds, null, 1)}\n`);
    process.stdout.write(`${JSON.stringify(told, null, 1)}\n`);
  }
  expect([...causes]).toContain("candidate_list");
}, 2_400_000);
