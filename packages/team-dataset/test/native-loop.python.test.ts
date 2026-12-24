// The native play backend through the real loop, end to end (ADR-031 section 3, ADR-032 section 7, N7 S8; the "it works" gate for M-A):
// `python -m areneon_ml.loop run` with the real full-tier root ledger and the real Ninjask module plays generations 1-3 natively where
// the routing admits them, on the committed fixtures-v1 teams, with the real policy worker, then trains and commits them.
//
// Needs the built module (`scripts/fetch-native-module.sh`: ARENEON_NINJASK_PYTHON (3.12), ARENEON_NINJASK_DATA, ARENEON_NINJASK_PYTHONPATH),
// the project's Python environment, and the full root ledger the repository's routing form names: fetch it with
//   node packages/team-dataset/scripts/native-campaign-ledger-asset.ts fetch \
//     --form config/backends/<format>.native-battle.routing.a2eddd7d-44618a3a-c661b677a5db.jsonl --out .tmp/native-ledger.jsonl
// (or point ARENEON_NATIVE_LEDGER at it). Skipped without them; required under ARENEON_REQUIRE_NINJASK=1.
import { createHash } from "node:crypto";
import { type ChildProcess, execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, readAdmissionLines, readBackendEventLog } from "@areneon/differential";
import { newStanding, routePlan } from "@areneon/native-engine-bridge";
import { ACTIVE_FORMAT, engineDataPath, loadEngine, planGeneration, poolShape, readFormTable, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { jcs } from "@areneon/differential";
import { GOLDEN_FORMAT } from "../../showdown-bridge/src/golden.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { HAVE_NATIVE, PYTHON_MESSAGE, PYTHON_OK, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const PYTHON = join(ROOT, ".venv/bin/python");
const FORMAT = ACTIVE_FORMAT;
const LEDGER = process.env.ARENEON_NATIVE_LEDGER ?? join(ROOT, ".tmp/native-ledger.jsonl");
const DATA = engineDataPath(GOLDEN_FORMAT);
const gen = (n: number): string => `g${String(n).padStart(6, "0")}`;
const GENERATIONS = Number(process.env.ARENEON_NATIVE_LOOP_GENERATIONS ?? 3);
const GAMES = 24;

const ready = HAVE_NATIVE && PYTHON_OK && existsSync(PYTHON) && existsSync(LEDGER);

interface RunSummary {
  resumed_from: number | null;
  generation: number;
  learner_state_hash: string;
}
interface GameRow {
  game: number;
  seed: string;
  opponent: string;
  outcome: string;
  winner: string | null;
  turns: number;
  forfeit?: unknown;
}

const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;

describe.skipIf(!ready && !REQUIRED)("the native backend through the real loop", () => {
  let dir: string;
  let configPath: string;
  let showdownConfig: string;
  let native: string;
  let nativeSummary: RunSummary;
  let showdown: string;
  let expected: { games: number; native: number; showdown: number; showdownGames: Set<number> };
  let policyId = "";

  const args = (config: string, runDir: string, generations: number, ...extra: string[]): string[] => [
    "-I", "-m", "areneon_ml.loop", "run", "--config", config, "--run-dir", runDir, "--engine-data", DATA,
    "--generations", String(generations), "--node", process.execPath, "--worker-python", PYTHON, ...extra,
  ];
  // The path without the wave: no tensor audit compares its games.
  const withLedger = ["--backend-ledger", LEDGER, "--unaudited-experiment"];
  const run = (config: string, runDir: string, ...extra: string[]): RunSummary => JSON.parse(execFileSync(PYTHON, args(config, runDir, GENERATIONS, ...extra), { encoding: "utf8", env: process.env, maxBuffer: 1 << 26 })) as RunSummary;
  const manifest = (runDir: string, g: number) => json<{ training_set_hash: string | null; checkpoints: Record<string, string> }>(runDir, "generations", gen(g), "manifest.json");
  const games = (runDir: string, g: number): GameRow[] => json<{ games: GameRow[] }>(runDir, "generations", gen(g), "generation.json").games;
  const partial = (runDir: string, g: number, ...path: string[]): string => join(runDir, "generations", `.${gen(g)}.partial`, ...path);

  /** Start the driver and SIGKILL its process group once `ready` holds; false when the driver finished first (the window was missed). */
  async function killWhen(runDir: string, ready: () => boolean): Promise<boolean> {
    const child: ChildProcess = spawn(PYTHON, args(configPath, runDir, GENERATIONS, ...withLedger), { env: process.env, detached: true, stdio: "ignore" });
    const exited = new Promise<number | null>((resolve) => child.once("close", (code) => resolve(code)));
    const deadline = Date.now() + 600_000;
    while (!ready()) {
      if (child.exitCode !== null) return false;
      if (Date.now() > deadline) throw new Error("the driver stalled before the kill point");
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    process.kill(-(child.pid as number), "SIGKILL");
    return (await exited) === null;
  }

  beforeAll(() => {
    if (REQUIRED) {
      expect(PYTHON_OK, PYTHON_MESSAGE).toBe(true);
      expect(HAVE_NATIVE, "the native module is not built").toBe(true);
      expect(existsSync(PYTHON), "the project's Python environment is missing").toBe(true);
      expect(existsSync(LEDGER), `the full root ledger is missing: ${LEDGER}`).toBe(true);
    }
    dir = mkdtempSync(join(tmpdir(), "areneon-native-loop-"));
    const engine = loadEngine();
    const ledger = readAdmissionLines(readFileSync(LEDGER, "utf8"), { showdown_commit: engine.commit });
    const source = join(DATASETS_DIR(FORMAT), "fixtures-v1");
    const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown>; seeds: Record<string, unknown> };
    const base = {
      ...tiny,
      seeds: { ...tiny.seeds, run_key: "native-loop-e2e" },
      team_dataset: { path: source, dataset_hash: verifiedDatasetHash(engine, source, FORMAT) },
      generation: { ...tiny.generation, games: GAMES },
    };
    showdownConfig = join(dir, "showdown.json");
    writeFileSync(showdownConfig, JSON.stringify(base));
    configPath = join(dir, "native.json");
    const backends = [{ kind: "battle-native", backend_format: ledger.backend.backend_format, backend_commit: ledger.backend.backend_commit, admission_hash: admissionHash(ledger), routing_format: 2, tier: "full" }];
    writeFileSync(configPath, JSON.stringify({ ...base, generation: { ...base.generation, backends } }));

    // The routing the loop's first native generation must follow, worked out from the ledger and the plan here.
    const config = readTrainingRunConfig(base);
    const pool = datasetTeamPool(engine, config as never);
    const forms = readFormTable(JSON.parse(readFileSync(join(ROOT, "fixtures/showdown", FORMAT, "form-table.json"), "utf8")), { showdown_commit: engine.commit, format_id: FORMAT });
    const plan = planGeneration(config, 1, poolShape(pool));
    const sideId = (e: (typeof plan)[number], seat: "p1" | "p2"): string => (e.opponent !== "self" && e.policy_seat !== seat ? e.opponent.policy_id : "policy:" + "a".repeat(64));
    const { routes, counts } = routePlan({ games: plan.map((e) => ({ game: e.game, teams: e.teams, actors: { p1: sideId(e, "p1"), p2: sideId(e, "p2") } })), teams: pool.teams as never, forms, standing: newStanding(ledger, "native", { routing_format: 2, tier: "full", experiment_arm: false }), pool_hash: "9".repeat(64) } as never);
    expected = { games: counts.games, native: counts.native, showdown: counts.showdown, showdownGames: new Set(routes.filter((r) => r.route === "showdown").map((r) => r.game)) };

    native = join(dir, "native");
    nativeSummary = run(configPath, native, ...withLedger);
    showdown = join(dir, "showdown");
    run(showdownConfig, showdown);
  }, 3_000_000);
  afterAll(() => {
    if (dir !== undefined && process.env.ARENEON_KEEP_RUN_DIR !== "1") rmSync(dir, { recursive: true, force: true });
    else if (dir !== undefined) process.stderr.write(`kept: ${dir}\n`);
  });

  it("commits generation 0 and then native generations, with the routing split the ledger and the plan give", () => {
    expect(nativeSummary).toMatchObject({ resumed_from: null, generation: GENERATIONS });
    expect(expected.native).toBeGreaterThan(0);
    // The plan holds games the ledger does not admit and the baseline's scripted games: those go to Showdown.
    expect(expected.showdown).toBeGreaterThan(0);
    const record = json<{ games: number; played: number; forfeits: number; native: Record<string, number> }>(native, "generations", gen(1), "league-run.json");
    expect(record.native).toMatchObject({ native_games: expected.native, routed_games: expected.showdown, divergences: 0 });
    expect((record.native.native_games as number) + (record.native.routed_games as number)).toBe(record.games);
    expect(record.games).toBe(expected.games);
    expect(record.native.shadow_games).toBeGreaterThan(0);
    expect(record.played + record.forfeits).toBe(record.games);
    for (const g of [2, 3]) {
      const later = json<{ games: number; native: Record<string, number> }>(native, "generations", gen(g), "league-run.json");
      expect((later.native.native_games as number) + (later.native.routed_games as number)).toBe(later.games);
      expect(later.native.divergences).toBe(0);
      // A run that revoked would fall back to Showdown and distort a measurement: every generation plays native games and shadows them.
      expect(later.native.native_games, `generation ${g}`).toBeGreaterThan(0);
      expect(later.native.shadow_games, `generation ${g}`).toBeGreaterThan(0);
    }
  });

  // The resume path after a revision (the ledger in force rebuilt from `native-ledger-delta.json`) is covered by the unit tests
  // (`native-ledger-delta.test.ts`, `tests/ml/loop/test_native_run.py`): a clean run never revises, and seeding a revision here would need
  // a doctored native engine or ledger.
  it("appends an event log that verifies, with a ledger and a taint event for each revision the shadow forced", () => {
    const log = join(native, "backend-events.jsonl");
    const events = existsSync(log) ? readBackendEventLog(readFileSync(log, "utf8")) : [];
    // The chain verifies (the reader checks it); a natural difference is a `ledger` event (cause shadow_difference) and, when an earlier
    // generation held a revoked entity, a `taint` of it, both at the generation whose attempt differed.
    for (const event of events) expect(["ledger", "taint", "mode"]).toContain(event.kind);
    const revised = events.filter((e) => e.kind === "ledger");
    for (const e of revised) expect(e.cause).toBe("shadow_difference");
    // Each revision is in that generation's summary with what the shadow saw (the differing games and where), and the generation then
    // committed an attempt whose own shadow found nothing.
    for (const g of [1, 2, 3]) {
      const summary = json<{ committed_attempt: number; attempts: { attempt: number; decision: { kind: string } }[]; events: { kind: string }[]; shadow: { attempt: number; differences: unknown[] }[]; native: { divergences: number } }>(native, "native", `${gen(g)}.json`);
      expect(summary.native.divergences).toBe(0);
      const last = summary.attempts.at(-1);
      expect(last?.decision.kind).toBe("commit");
      expect(summary.committed_attempt).toBe(last?.attempt);
      const differing = summary.shadow.filter((s) => s.differences.length > 0).length;
      expect(summary.events.filter((e) => e.kind === "ledger").length).toBe(differing);
    }
    expect(revised.length).toBe(events.filter((e) => e.kind === "ledger").length);
  });

  it("loads the training set with the routed id: the games sent to Showdown are labelled with it, the pair's own with the pair's id", () => {
    for (const g of [1, 2, 3]) {
      const set = json<{ behaviour_policy_id: string; routed_behaviour_policy_id?: string; learner_ready: boolean; episode_hashes: string[] }>(native, "generations", gen(g), "training-set.json");
      const pair = manifest(native, g - 1).checkpoints;
      const identity = { preview: pair.preview as string, battle: pair.battle as string, mode: "sample", temperature: 1, precision: "float32" };
      policyId = `policy:${createHash("sha256").update(jcs(identity)).digest("hex")}`;
      expect(set.behaviour_policy_id).toBe(policyId);
      expect(set.routed_behaviour_policy_id).toBe(`policy:${createHash("sha256").update(jcs({ native_routed_of: policyId })).digest("hex")}`);
      expect(set.learner_ready).toBe(true);
      // The learner trained on it: the next generation is committed with this one as its training set.
      expect(manifest(native, g).training_set_hash).not.toBeNull();
    }
  });

  it("plays the games routed to Showdown, and the native games, as the pinned engine plays them: the loop's re-simulation accepts each", () => {
    // A routed game is played under the routed id, which keys the sampler's draws, so it is another sample of the same pair than the
    // plain Showdown run's game; what must hold is that every game of generation 1, on either engine, is a game the pinned engine
    // reproduces line for line from its seed, teams and choices (`inspect --resimulate` refuses any difference).
    const a = games(native, 1);
    const b = games(showdown, 1);
    expect(a.map((r) => [r.game, r.seed])).toEqual(b.map((r) => [r.game, r.seed]));
    expect(expected.showdownGames.size).toBe(expected.showdown);
    const chosen = [...expected.showdownGames, ...a.filter((r) => !expected.showdownGames.has(r.game) && r.outcome === "played").slice(0, 4).map((r) => r.game)];
    // The plain inspector (every page, the routed rows included) reads the run too.
    execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "inspect", "--run-dir", native, "--out", join(dir, "inspect"), "--node", process.execPath, "--engine-data", DATA], { encoding: "utf8", env: process.env, maxBuffer: 1 << 26 });
    expect(existsSync(join(dir, "inspect", "index.html"))).toBe(true);
    for (const game of chosen) {
      const out = join(dir, `resim-${game}`);
      const inspect = (): string => execFileSync(PYTHON, ["-I", "-m", "areneon_ml.loop", "inspect", "--run-dir", native, "--resimulate", `1:${game}`, "--out", out, "--node", process.execPath, "--engine-data", DATA], { encoding: "utf8", env: process.env, maxBuffer: 1 << 26, stdio: ["ignore", "pipe", "pipe"] });
      try {
        inspect();
      } catch (error) {
        throw new Error(`game ${game} was not reproduced by the pinned engine: ${String((error as { stderr?: unknown }).stderr)}`, { cause: error });
      }
      expect(existsSync(join(out, "resimulations", gen(1), `game-${String(game).padStart(6, "0")}.html`)), `game ${game}`).toBe(true);
    }
  }, 900_000);

  it("reaches the same hashes after a kill at a stage and a resume", async () => {
    const play = join(dir, "killed-playing");
    expect(await killWhen(play, () => existsSync(partial(play, 2))), "the driver finished before the play-stage kill").toBe(true);
    const resumedPlay = run(configPath, play, ...withLedger);
    expect(resumedPlay.learner_state_hash).toBe(nativeSummary.learner_state_hash);
    // The seal window: the driver has trained and is sealing.
    for (let attempt = 1; ; attempt++) {
      const at = join(dir, `killed-sealing-${attempt}`);
      const signalled = await killWhen(at, () => existsSync(partial(at, 2, "train-report.json")) && !existsSync(partial(at, 2, "manifest.json")));
      const killed = signalled && existsSync(partial(at, 2)) && !existsSync(join(at, "generations", gen(2)));
      if (killed) {
        expect(run(configPath, at, ...withLedger).learner_state_hash).toBe(nativeSummary.learner_state_hash);
        for (const g of [1, 2, 3]) expect(manifest(at, g).training_set_hash).toBe(manifest(native, g).training_set_hash);
        const log = (root: string): unknown[] => (existsSync(join(root, "backend-events.jsonl")) ? readFileSync(join(root, "backend-events.jsonl"), "utf8").trim().split("\n").map((l) => { const { at: _at, prev: _prev, admission_hash: _hash, ...rest } = JSON.parse(l) as Record<string, unknown>; return rest; }) : []);
        expect(log(at)).toEqual(log(native));
        break;
      }
      if (attempt === 5) throw new Error("the seal window was missed five times");
    }
    expect(readdirSync(join(play, "generations")).filter((n) => n.endsWith(".partial"))).toEqual([]);
  }, 3_000_000);
});
