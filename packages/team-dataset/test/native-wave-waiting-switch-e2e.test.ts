// A forced switch while the partner's own switch waits, through a whole training generation on the real engine: the launcher, the inference
// service with a Rust worker (the path a run plays on), the network's own choices, the tensor audit, the shadow replay, the Episode writer and
// the commit. The teams hold nothing but entry hazards and Golisopod (Emergency Exit), so an untrained pair reaches the state within a few
// games. An engine whose lists offer the waiting Pokemon does not commit its first round here: it skips more games than the cap allows, or the
// writer refuses the record.
//
// It needs what `native-wave-e2e.test.ts` needs, and runs beside it in the `ninjask` job (ARENEON_REQUIRE_NINJASK=1: no skip).
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, activeFormatSample, CANDIDATE_RULE, decisionWaiting, engineDataPath, type Episode, loadEngine, type PokemonSet, readEpisode, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { HAVE_NATIVE, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { GOLDEN_FORMAT } from "../../showdown-bridge/src/golden.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { runWaveLauncher } from "../src/throughput/wave-launcher.ts";
import { writeAimedDataset } from "./aimed-dataset.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const python = process.env.ARENEON_WAVE_HOST_PYTHON;
const loopPy = process.env.ARENEON_LOOP_PY_PATH;
const ledgerPath = process.env.ARENEON_NATIVE_LEDGER;
const data = process.env.ARENEON_NINJASK_DATA;
const worker = process.env.ARENEON_WAVE_WORKER;
const ENGINE_DATA = engineDataPath(GOLDEN_FORMAT);
const available = HAVE_NATIVE && python !== undefined && loopPy !== undefined && data !== undefined && worker !== undefined && ledgerPath !== undefined && existsSync(ledgerPath);
if (!available && REQUIRED) throw new Error("ARENEON_REQUIRE_NINJASK=1: the native module, ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH, ARENEON_WAVE_WORKER and ARENEON_NATIVE_LEDGER (a fetched ledger) are needed");

const GAMES = 24;

const mon = (species: string, ability: string, moves: string[], hp = 0): PokemonSet =>
  ({ name: species, species, item: "", ability, moves, nature: "Hardy", gender: "", evs: { hp, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 }) as PokemonSet;
/** Teams whose every other Pokemon only sets hazards: few choices, so an untrained policy switches both Pokemon often. */
const team = (hp: number): PokemonSet[] => [
  mon("Golisopod", "Emergency Exit", ["Spikes"], hp),
  mon("Garchomp", "Rough Skin", ["Stealth Rock", "Spikes"]),
  mon("Gliscor", "Sand Veil", ["Stealth Rock", "Spikes"]),
  mon("Skarmory", "Sturdy", ["Stealth Rock", "Spikes"]),
  mon("Excadrill", "Sand Rush", ["Stealth Rock"]),
  mon("Forretress", "Sturdy", ["Stealth Rock", "Spikes"]),
];

describe.skipIf(!available)("a forced switch while the partner's switch waits, through a whole native generation", () => {
  const dir = available ? mkdtempSync(join(tmpdir(), "areneon-waiting-e2e-")) : "";
  afterAll(() => {
    if (dir !== "") rmSync(dir, { recursive: true, force: true });
  });
  const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;
  const run = (command: string, args: readonly string[], env: Record<string, string | undefined>): string => execFileSync(command, [...args], { env: { ...process.env, ...env }, encoding: "utf8", maxBuffer: 1 << 26 });

  it("is answered by the network, passes every check and is committed", async () => {
    const engine = loadEngine();
    const ledger = readAdmissionLines(readFileSync(ledgerPath as string, "utf8"), { showdown_commit: engine.commit });
    const dataset = join(dir, "teams");
    writeAimedDataset(engine, ACTIVE_FORMAT, dataset, { dev: [team(0), team(4), team(12), team(20)], validation: [team(32)] });
    const tiny = activeFormatSample(json<{ generation: Record<string, unknown>; seeds: Record<string, unknown> }>(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"));
    const config = {
      ...tiny,
      seeds: { ...tiny.seeds, run_key: "waiting-switch-e2e" },
      ...(ledger.tier === "provisional" ? { experiment_arm: true } : {}),
      team_dataset: { path: dataset, dataset_hash: verifiedDatasetHash(engine, dataset, ACTIVE_FORMAT) },
      generation: { ...tiny.generation, games: GAMES, max_turns: 100, backends: [{ kind: "battle-native", backend_format: ledger.backend.backend_format, backend_commit: ledger.backend.backend_commit, admission_hash: admissionHash(ledger), routing_format: 2, tier: ledger.tier }] },
    };
    const configPath = join(dir, "config.json");
    writeFileSync(configPath, JSON.stringify(config));
    const { known_synthetic } = datasetTeamPool(engine, readTrainingRunConfig(config) as never);
    const runDir = join(dir, "run");
    const { checkpoints } = JSON.parse(run(python as string, ["-I", "-m", "areneon_ml.loop", "run", "--config", configPath, "--run-dir", runDir, "--engine-data", ENGINE_DATA, "--generations", "0", "--node", process.execPath, "--worker-python", python as string, "--backend-ledger", ledgerPath as string], {})) as { checkpoints: { preview: string; battle: string } };
    const service = [
      "env", `PYTHONPATH=${loopPy as string}`, python as string, "-m", "areneon_ml.native_play.service", "--worker-bin", worker as string, "--dex", `${data as string}/format/${ACTIVE_FORMAT}.json`, "--root", ROOT, "--run-dir", runDir,
      "--preview", checkpoints.preview, "--battle", checkpoints.battle, "--engine-data", ENGINE_DATA, "--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4",
    ];
    await runWaveLauncher(
      [
        "--native-wave", "--native-threads", "2", "--native-workers", "1", "--arm-report", join(dir, "report.json"), "--work-dir", join(dir, "work"), "--config", configPath, "--run-dir", runDir, "--preview", checkpoints.preview, "--battle", checkpoints.battle,
        "--engine-data", ENGINE_DATA, "--worker-python", python as string, "--ids-python", python as string, "--backend-ledger", ledgerPath as string,
      ],
      { repoRoot: ROOT, env: { ...process.env, ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(service) }, run },
    ).catch((error: unknown) => {
      // The launcher says only that the round is void; the native summary beside it says why.
      const why = join(dir, "work", "native-summary.json");
      throw new Error(`${(error as Error).message}\n${existsSync(why) ? readFileSync(why, "utf8").slice(0, 4000) : "no native summary"}`);
    });

    const summary = json<{ attempts: { canary_failed: boolean }[]; committed_attempt: number; native: { native_games: number; routed_games: number; shadow_games: number; divergences: number }; tensor_audit: { mode: string; mismatched: number } }>(dir, "work", "native-summary.json");
    // The first round is the committed one: no attempt was thrown away for a list.
    expect(summary.attempts).toHaveLength(1);
    expect(summary.tensor_audit).toMatchObject({ mode: "full", mismatched: 0 });
    expect(summary.native.divergences).toBe(0);
    expect(summary.native.shadow_games).toBeGreaterThan(0);

    const native = new Set(json<{ games: { game: number; engine?: string }[] }>(dir, "work", "play", "generation.json").games.filter((g) => g.engine === "native").map((g) => g.game));
    expect(native.size).toBeGreaterThan(0);
    const seen = { p1: 0, p2: 0 };
    const episodes = join(dir, "work", "play", "episodes");
    for (const name of readdirSync(episodes).filter((n) => n.endsWith(".json"))) {
      const episode: Episode = await readEpisode(json(episodes, name), { known_synthetic, engine });
      const waiting = decisionWaiting(episode);
      expect(episode.provenance.candidate_rule, name).toBe(waiting.size === 0 ? undefined : CANDIDATE_RULE);
      for (const [seq, slots] of waiting) {
        const decision = episode.decisions.find((d) => d.identity.request_seq === seq);
        // The replacement the network chose is another Pokemon than the one its own waiting switch brings in.
        expect(decision?.choice, name).toMatch(/^(?:pass, switch \d|switch \d, pass)$/);
        for (const slot of slots) expect(decision?.choice, name).not.toContain(`switch ${slot}`);
        seen[episode.player as "p1" | "p2"] += 1;
      }
    }
    process.stdout.write(`${JSON.stringify({ native: native.size, seen })}\n`);
    expect(seen.p1).toBeGreaterThan(0);
    expect(seen.p2).toBeGreaterThan(0);
  }, 1_200_000);
});
