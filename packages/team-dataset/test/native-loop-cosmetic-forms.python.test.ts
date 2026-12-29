// Training games with a cosmetic form that the engine data has no row of (Florges-Blue, say), through the training loop as a mixed run plays it: `python -m
// areneon_ml.loop run --native-wave` on the real engine, the dataset's teams mixed with the teams of a snapshot, open and closed sheets, a pair that reads the
// opponent sheet and the damage rows, and a scripted opponent. Every team of the snapshot holds such a form, without a nickname, as its first Pokemon. The routing
// ledger admits none of them, so each game with one on either side is played on Showdown while the others stay native: no seat forfeits, no game is refused, and
// the learner trains on those games. The snapshot's teams are generated ones with the form put in.
//
// Needs what `native-wave-e2e.test.ts` needs, with the built worker. The `ninjask` CI job sets it and requires it (ARENEON_REQUIRE_NINJASK=1); elsewhere it is skipped.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_OPEN_FORMAT, activeFormatSample, computedFeatureSetup, engineDataPath, goldenTeamVocabulary, importPaste, NATIVE_PROBE_FORMAT, nativeLedgerPath, PINNED_NINJASK_COMMIT, type PokemonSet, readTrainingRunConfig, resolveFormat } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { HAVE_NATIVE, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetPoolSource } from "../src/loop-pool.ts";
import { buildPublicTeams, readIntake, writePublicTeams } from "../src/public-teams-build.ts";
import { engine, FORMAT } from "./support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const python = process.env.ARENEON_WAVE_HOST_PYTHON;
const loopPy = process.env.ARENEON_LOOP_PY_PATH;
const ledgerPath = process.env.ARENEON_NATIVE_LEDGER;
const data = process.env.ARENEON_NINJASK_DATA;
const worker = process.env.ARENEON_WAVE_WORKER;
const available = HAVE_NATIVE && python !== undefined && loopPy !== undefined && data !== undefined && worker !== undefined && existsSync(worker) && ledgerPath !== undefined && existsSync(ledgerPath);
if (!available && REQUIRED) throw new Error("ARENEON_REQUIRE_NINJASK=1: the native module, ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH, ARENEON_WAVE_WORKER (a built worker) and ARENEON_NATIVE_LEDGER (a fetched ledger) are needed");

const GAMES = 24;
const SEATS = ["p1", "p2"] as const;
type Seat = (typeof SEATS)[number];
interface Plan {
  game: number;
  seed: string;
  format_id: string;
  teams: Record<Seat, number>;
}
interface Example {
  episode_hash: string;
  candidate_features: { rows: unknown[] };
  opponent_sheet: { slots: { species: string; ability: { source: string } }[] };
}
const today = new Date().toISOString().slice(0, 10);
const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;
const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");
const set = (species: string, ability: string, moves: string[], gender = ""): object => ({ species, item: null, ability, nature: "Modest", gender: gender === "" ? null : gender, moves, stat_points: { hp: 32, atk: 0, def: 0, spa: 32, spd: 2, spe: 0 } });
/** The committed table, form to base species, read here as a file: with the reader's own table broken, this test must fail in the run and not in its setup. */
const BASE_OF = json<{ forms: Record<string, string> }>(ROOT, "fixtures/showdown", FORMAT, "cosmetic-forms.json").forms;
/** One form of each species that has them. */
const FORMS = [
  set("Florges-Blue", "Flower Veil", ["Moonblast", "Protect", "Dazzling Gleam", "Calm Mind"], "F"),
  set("Furfrou-La Reine", "Fur Coat", ["Protect", "Thunder Wave", "Dark Pulse", "Hyper Voice"]),
  set("Alcremie-Salted-Cream", "Sweet Veil", ["Dazzling Gleam", "Protect", "Calm Mind", "Recover"], "F"),
];

describe.skipIf(!available)("a mixed run whose snapshot teams hold cosmetic forms", () => {
  let dir: string;
  /** The form each team of the pool holds, by its index in the pool. */
  let formOf: (string | undefined)[];
  let generation: string;
  let plan: Plan[];
  let games: { game: number; engine: string; outcome: string }[];
  const formAt = (game: number, seat: Seat): string | undefined => formOf[(plan.find((entry) => entry.game === game) as Plan).teams[seat]];
  let ended: { status: number | null; stderr: string };

  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "areneon-forms-loop-"));
    const source = join(DATASETS_DIR(FORMAT), "fixtures-v1");
    const teams = readFileSync(join(source, "teams-dev.jsonl"), "utf8").trim().split("\n").slice(0, 12).map((line) => importPaste(engine, (JSON.parse(line) as { paste: string }).paste));
    const built = buildPublicTeams({
      engine,
      intake: readIntake(
        {
          format: "public-teams-intake/1", data_class: "private", format_id: FORMAT, split: { shared_species: 5, holdout_ppm: 100_000, seed: "forms/split" }, completion: { seed: "forms/spreads", min_points: 1, usage_table_hash: null },
          sources: [{ source_id: "league", url: "https://example.invalid/teams", retrieved_on: "2026-12-01", delete_after: "9999-12-31", content_sha256: "a".repeat(64), terms: null, grant_ref: "a decision" }],
          teams: teams.map((team, i) => ({
            source_id: "league", item_id: `t${i}`, result: null,
            sets: [FORMS[i % FORMS.length], ...team.slice(1).map((one) => ({ species: one.species, item: one.item === "" ? null : one.item, ability: one.ability, nature: one.nature, gender: one.gender === "" ? null : one.gender, moves: [...one.moves], stat_points: { ...one.evs } }))],
          })),
        },
        today,
      ),
    });
    const snapshots = join(dir, "public");
    mkdirSync(snapshots, { mode: 0o700 });
    writePublicTeams(snapshots, built);

    const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, FORMAT).manifest });
    const ledger = readAdmissionLines(readFileSync(ledgerPath as string, "utf8"), { showdown_commit: engine.commit });
    const tiny = activeFormatSample(json<{ generation: Record<string, unknown>; seeds: Record<string, unknown>; model: { encoder: object } }>(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"));
    const encoder = (feature_set_hash: string): object => ({
      ...tiny.model.encoder, max_moves: 8,
      options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: features_hash }, candidate_features: { feature_set: "probe-damage-sheet/1", feature_set_hash } },
    });
    const feature_set_hash = computedFeatureSetup(engine, readTrainingRunConfig({ ...tiny, model: { ...tiny.model, encoder: encoder("0".repeat(64)) } }))?.found as string;
    const config = {
      ...tiny,
      seeds: { ...tiny.seeds, run_key: "native-loop-forms" },
      model: { ...tiny.model, encoder: encoder(feature_set_hash) },
      ...(ledger.tier === "provisional" ? { experiment_arm: true } : {}),
      team_dataset: { path: source, dataset_hash: verifiedDatasetHash(engine, source, FORMAT) },
      public_teams: { path: snapshots, snapshot_hash: built.snapshot_hash, share_permille: 500 },
      generation: {
        ...tiny.generation, games: GAMES, max_turns: 100, baseline_games: [{ actor: "random-legal", policy_id: "random-legal@v1", games: 4 }, { actor: "actor-rule", policy_id: "actor-rule@v1", games: 4 }],
        backends: [
          { kind: "battle-native", backend_format: ledger.backend.backend_format, backend_commit: ledger.backend.backend_commit, admission_hash: admissionHash(ledger), routing_format: 2, tier: ledger.tier },
          { kind: "probe-native", backend_format: NATIVE_PROBE_FORMAT, backend_commit: PINNED_NINJASK_COMMIT, admission_hash: json<{ admission_hash: string }>(ROOT, nativeLedgerPath(FORMAT, "probe-report")).admission_hash },
        ],
      },
      sheet_regimes: { open_format: ACTIVE_OPEN_FORMAT, closed_share_ppm: 500_000, open_only_generations: 0, closed_sheet_source: "belief" },
    };
    const configPath = join(dir, "config.json");
    writeFileSync(configPath, JSON.stringify(config));
    const interim = (): never => {
      throw new Error("the interim pool is not asked");
    };
    const pool = datasetPoolSource(interim, () => today)(engine, readTrainingRunConfig(config) as never);
    formOf = pool.teams.map((team) => (team as PokemonSet[]).map((one) => toId(one.species)).find((id) => Object.hasOwn(BASE_OF, id)));
    // The validator filled in the base species' name, as the engine prints it: no nickname tells the form.
    expect(new Set(pool.teams.flatMap((team) => (team as PokemonSet[]).filter((one) => Object.hasOwn(BASE_OF, toId(one.species))).map((one) => one.name)))).toEqual(new Set(["Florges", "Furfrou", "Alcremie"]));

    const service = JSON.stringify([
      "env", `PYTHONPATH=${loopPy}`, python as string, "-m", "areneon_ml.native_play.service", "--worker-bin", worker as string, "--dex", `${data}/format/${FORMAT}.json`, "--root", ROOT,
      "--engine-data", engineDataPath(FORMAT), "--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4",
    ]);
    const runDir = join(dir, "run");
    ended = spawnSync(
      python as string,
      [
        "-I", "-m", "areneon_ml.loop", "run", "--config", configPath, "--run-dir", runDir, "--engine-data", engineDataPath(FORMAT), "--generations", "1", "--node", process.execPath, "--worker-python", python as string,
        "--backend-ledger", ledgerPath as string, "--native-wave", "--native-workers", "1", "--native-threads", "2", "--no-memory-guard",
      ],
      { cwd: ROOT, env: { ...process.env, ARENEON_WAVE_SERVICE_COMMAND: service, ARENEON_RINV_CACHE: join(dir, "cache") }, encoding: "utf8", maxBuffer: 1 << 26 },
    );
    if (ended.status !== 0) return; // the first test says why
    generation = join(runDir, "generations", "g000001");
    plan = json(generation, "plan.json");
    ({ games } = json<{ games: typeof games }>(generation, "generation.json"));
  }, 1_200_000);
  afterAll(() => {
    if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
  });

  it("plays every game with such a form on Showdown and to its end, and the others natively", () => {
    expect(ended.status, ended.stderr).toBe(0);
    expect(games.every(({ outcome }) => outcome === "played")).toBe(true);
    expect(json(generation, "league-run.json")).toMatchObject({ played: games.length, forfeits: 0, native: { divergences: 0 } });
    const native = games.filter(({ engine: by }) => by === "native");
    expect(native.length).toBeGreaterThan(0);
    expect(native.filter(({ game }) => SEATS.some((seat) => formAt(game, seat) !== undefined))).toEqual([]);
  });

  it("trains on every decision of those games, with the form on the own side and on the opposing one, with closed and with open sheets", () => {
    const planOf = new Map(plan.map((entry) => [entry.seed, entry]));
    const examples = new Map<string, Example[]>();
    for (const line of readFileSync(join(generation, "stream.jsonl"), "utf8").trim().split("\n")) {
      const example = JSON.parse(line) as Example;
      examples.set(example.episode_hash, [...(examples.get(example.episode_hash) ?? []), example]);
    }
    const seen = new Set<string>();
    for (const [hash, list] of examples) {
      const { player, provenance } = json<{ player: Seat; provenance: { collection: { seed: string } } }>(generation, "episodes", `${hash}.json`);
      const entry = planOf.get(provenance.collection.seed) as Plan;
      const own = formAt(entry.game, player);
      const foe = formAt(entry.game, player === "p1" ? "p2" : "p1");
      if (own === undefined && foe === undefined) continue;
      expect(list.some(({ candidate_features: { rows } }) => rows.length > 0)).toBe(true);
      // The network is told of the form as its base species, and in an open game with the set the sheet gives.
      if (foe !== undefined) {
        const slots = list.map(({ opponent_sheet }) => opponent_sheet.slots.find(({ species }) => species === BASE_OF[foe]));
        expect(slots.every((slot) => slot !== undefined && (entry.format_id !== ACTIVE_OPEN_FORMAT || slot.ability.source === "sheet"))).toBe(true);
      }
      for (const [side, form] of [["own", own], ["foe", foe]] as const) if (form !== undefined) seen.add(`${side} ${entry.format_id}`);
    }
    expect(seen).toEqual(new Set(["own", "foe"].flatMap((side) => [FORMAT, ACTIVE_OPEN_FORMAT].map((format) => `${side} ${format}`))));
    // No Episode of those games is missing from the training data, whole or in part.
    for (const file of readdirSync(join(generation, "episodes")).filter((name) => name.endsWith(".json"))) {
      const { decisions, provenance } = json<{ decisions: unknown[]; provenance: { behaviour_policy_id: string; collection: { seed: string } } }>(generation, "episodes", file);
      const { game } = planOf.get(provenance.collection.seed) as Plan;
      if (!provenance.behaviour_policy_id.startsWith("policy:") || SEATS.every((seat) => formAt(game, seat) === undefined)) continue;
      expect(examples.get(file.replace(".json", ""))?.length, `game ${game}`).toBe(decisions.length);
    }
    // The learner's own count: it read and used each of them.
    const { preview, battle } = json<Record<"preview" | "battle", { steps: number }>>(generation, "train-report.json");
    expect(preview.steps + battle.steps).toBe([...examples.values()].flat().length);
  });
});
