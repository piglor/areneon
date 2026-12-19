// The engine-swap arms: the plan, the backend driver, the report, the command. The driver is checked on the pinned engine's own
// battle backend against `runBattle` (no native module needed), and on the native backend where the built module is given.
import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { freshSeed, readRoutingForm, routingView } from "@areneon/differential";
import { routingEntities } from "@areneon/differential/battle";
import { NATIVE_BATTLE_FORMAT, nativeBattleBackend, routeEntities } from "@areneon/native-engine-bridge";
import { ACTIVE_FORMAT, GOLDEN_FORMAT, loadEngine, nativeLedgerPath, PINNED_SHOWDOWN_COMMIT, readArmReport, readFormTable, showdownBattleBackend } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { ArmUsageError, armPool, armPoolDetail, NATIVE_THREADS_DEFAULT, runEngineArm } from "../src/native-engine-arm-cli.ts";
import { engineArmReport, type GameResult, planHash, plannedGame, playOnBackend, playShowdownGame } from "../src/native-engine-arm.ts";

import { PYTHON_MESSAGE, PYTHON_OK } from "../../native-engine-bridge/test/support.ts";
const FORMAT = ACTIVE_FORMAT;
const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const engine = loadEngine();
const SEED = "a".repeat(64);
const PY = process.env.ARENEON_NINJASK_PYTHON;
const DATA = process.env.ARENEON_NINJASK_DATA;
const MODULE = process.env.ARENEON_NINJASK_PYTHONPATH;
const HAVE_NATIVE = PY !== undefined && DATA !== undefined && MODULE !== undefined && existsSync(join(DATA, "format", `${FORMAT}.json`));
const REQUIRED = process.env.ARENEON_REQUIRE_NINJASK === "1";
const COMMIT = "63b789094ffb77dad98bc726834f3d4751279215";

let pool: ReturnType<typeof armPool>;
beforeAll(() => {
  pool = armPool(engine);
}, 120_000);

describe("the pool", () => {
  it("is read for the active format, not the run-config sample's own", () => {
    const detail = armPoolDetail(engine);
    expect(detail.pool.hashes.length).toBeGreaterThan(0);
    expect(detail.dataset_hash).toMatch(/^[0-9a-f]{64}$/);
  });
});

describe("the plan", () => {
  it("is a function of (seed, index) alone, draws teams from the pool and differs per index and seed", () => {
    const a = plannedGame(SEED, pool, 3);
    expect(plannedGame(SEED, pool, 3)).toEqual(a);
    expect(plannedGame(SEED, pool, 4).seed).not.toBe(a.seed);
    expect(plannedGame("b".repeat(64), pool, 3).seed).not.toBe(a.seed);
    expect(a.teams.p1.length).toBeGreaterThan(0);
    expect(a.actor_seeds.p1).not.toBe(a.actor_seeds.p2);
    expect(planHash([a])).toMatch(/^[0-9a-f]{64}$/);
    expect(planHash([a])).not.toBe(planHash([plannedGame(SEED, pool, 4)]));
  });
});

describe("the backend driver", () => {
  it("plays the games the runner plays: same winners, turns, decisions and channels (the pinned engine's own backend)", async () => {
    const games = [0, 1, 2, 3].map((i) => plannedGame(SEED, pool, i));
    const reference: GameResult[] = [];
    for (const g of games) reference.push(await playShowdownGame(engine, FORMAT, g, 100));
    const backend = showdownBattleBackend(engine);
    const driven = playOnBackend(backend as never, FORMAT, games, 100, 3);
    expect(driven).toEqual(reference);
    expect(reference.every((r) => r.decisions > 4 && r.turns > 0)).toBe(true);
  }, 300_000);
  it("cuts a game past the turn cap with forcetie, as the runner does", async () => {
    const games = [0, 1].map((i) => plannedGame(SEED, pool, i));
    const cap = 2;
    const reference: GameResult[] = [];
    for (const g of games) reference.push(await playShowdownGame(engine, FORMAT, g, cap));
    const driven = playOnBackend(showdownBattleBackend(engine) as never, FORMAT, games, cap, 2);
    expect(driven.map((r) => [r.winner, r.turns])).toEqual(reference.map((r) => [r.winner, r.turns]));
    expect(driven.map((r) => r.digest)).toEqual(reference.map((r) => r.digest));
    expect(reference.every((r) => r.turns === cap + 1 && r.winner === null)).toBe(true);
  }, 300_000);
  it("refuses a backend that refuses a start or a step", () => {
    const refusing = { ...showdownBattleBackend(engine), start: () => [{ ok: false as const, error: new Error("no") }] };
    expect(() => playOnBackend(refusing as never, FORMAT, [plannedGame(SEED, pool, 0)], 10, 1)).toThrow("refused game 0");
    const real = showdownBattleBackend(engine);
    const stepRefuse = { ...real, start: real.start.bind(real), release: real.release.bind(real), step: () => [{ ok: false as const, error: new Error("no") }] };
    expect(() => playOnBackend(stepRefuse as never, FORMAT, [plannedGame(SEED, pool, 0)], 10, 1)).toThrow("refused a step");
  });
});

describe("the arm report", () => {
  it("is a valid ArmReport with the counts of its results and no CPU claim of its own", () => {
    const games = [plannedGame(SEED, pool, 0)];
    const results: GameResult[] = [{ index: 0, winner: "p1", turns: 9, decisions: 31, digest: "d".repeat(64) }];
    const input = { games, results, pool_id: "fixtures-v1", pool_hash: "9".repeat(64), max_turns: 100, concurrency: 32, phases: [{ name: "start", kind: "warmup" as const, wall_ms: 5 }, { name: "play", kind: "play" as const, wall_ms: 50 }] };
    const showdown = readArmReport(engineArmReport({ ...input, kind: "showdown" }));
    expect(showdown).toMatchObject({ arm: { id: "showdown-engine" }, counts: { games: 1, games_on_showdown: 1, decisions: 31, scripted_decisions: 0 }, stages: [], gpu_used: false });
    const native = readArmReport(engineArmReport({ ...input, kind: "native", server_ms: 12.4 }));
    expect(native).toMatchObject({ arm: { id: "native-engine" }, counts: { games_on_showdown: 0 }, stages: [{ name: "native_server_wait", ms: 12 }] });
    expect(native.plan).toEqual(showdown.plan);
    expect(native.phases.every((p) => p.cpu_ms === null)).toBe(true);
  });
});

describe("the command", () => {
  it("gives the engine one thread unless told otherwise", () => {
    expect(NATIVE_THREADS_DEFAULT).toBe("1");
  });
  const out = () => mkdtempSync(join(tmpdir(), "engine-arm-"));
  it("plays the Showdown arm and leaves a report and per-game digests", async () => {
    const dir = out();
    const { results } = await runEngineArm(["--engine", "showdown", "--fork-commit", COMMIT, "--games", "2", "--max-turns", "100", "--report", join(dir, "r.json"), "--games-out", join(dir, "g.jsonl")], ROOT);
    expect(results).toHaveLength(2);
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "r.json"), "utf8")));
    expect(report.counts.games).toBe(2);
    expect(readFileSync(join(dir, "g.jsonl"), "utf8").trim().split("\n")).toHaveLength(2);
  }, 300_000);
  it("plays the native arm over a stand-in backend (the pinned engine's own) and reports the server wait of the backend", async () => {
    const dir = out();
    let waited = 0;
    const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined, closeAndWait: async () => void (waited += 1), counts: { server_ms: 7.6 } });
    const { results } = await runEngineArm(["--engine", "native", "--games", "3", "--concurrency", "2", "--report", join(dir, "r.json"), "--fork-commit", COMMIT], ROOT, { native: stand as never });
    expect(results).toHaveLength(3);
    expect(waited).toBe(1);
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "r.json"), "utf8")));
    expect(report).toMatchObject({ arm: { id: "native-engine" }, counts: { games: 3, games_on_showdown: 0 }, stages: [{ name: "native_server_wait", ms: 8 }] });
  }, 300_000);
  it("gives both arms one plan: the same plan hash and the same games, whichever engine plays them", async () => {
    const dir = out();
    const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined, counts: { server_ms: 1 } });
    const sd = await runEngineArm(["--engine", "showdown", "--games", "4", "--fork-commit", COMMIT, "--report", join(dir, "sd.json")], ROOT);
    const nat = await runEngineArm(["--engine", "native", "--games", "4", "--concurrency", "3", "--fork-commit", COMMIT, "--report", join(dir, "nat.json")], ROOT, { native: stand as never });
    expect(nat.results).toEqual(sd.results);
    const plan = (file: string) => readArmReport(JSON.parse(readFileSync(join(dir, file), "utf8"))).plan;
    expect(plan("nat.json")).toEqual(plan("sd.json"));
    const other = await runEngineArm(["--engine", "showdown", "--games", "4", "--fork-commit", "d".repeat(40), "--report", join(dir, "o.json")], ROOT);
    expect(other.results.map((r) => r.digest)).not.toEqual(sd.results.map((r) => r.digest));
  }, 600_000);
  it("fails when the native server does not start (the real backend is built from the flags)", async () => {
    const dir = out();
    const args = ["--engine", "native", "--games", "1", "--report", join(dir, "r.json"), "--native-python", "/bin/false", "--native-data", "/nonexistent", "--native-module", "/nonexistent", "--fork-commit", COMMIT, "--native-start-ms", "300", "--native-threads", "2"];
    await expect(runEngineArm(args, ROOT)).rejects.toThrow("did not start in time");
  }, 120_000);
  it.each([
    [["--engine", "gpu", "--games", "1", "--report", "x"], "--engine is showdown or native"],
    [["--engine", "showdown", "--games", "0", "--report", "x"], "--games must be an integer of at least 1"],
    [["--engine", "showdown", "--games", "1"], "--report is required"],
    [["--engine", "showdown", "--games", "1", "--report", "x"], "--fork-commit is required"],
    [["--engine", "native", "--games", "1", "--report", "x", "--fork-commit", COMMIT], "the native arm needs"],
    [["--nope"], "Unknown option"],
  ])("refuses %j", async (args, message) => {
    await expect(runEngineArm(args, ROOT)).rejects.toThrow(ArmUsageError);
    await expect(runEngineArm(args, ROOT)).rejects.toThrow(message);
  }, 120_000);
});

it("has the built module when it is required", () => {
  if (REQUIRED) expect(PYTHON_OK, PYTHON_MESSAGE).toBe(true);
  if (REQUIRED) expect(HAVE_NATIVE).toBe(true);
});

(HAVE_NATIVE ? describe : describe.skip)("the native arm against the Showdown arm", () => {
  it("plays the same games with the same decisions, with no verdicts", async () => {
    const games = [0, 1, 2, 3, 4, 5].map((i) => plannedGame(SEED, pool, i));
    const reference: GameResult[] = [];
    for (const g of games) reference.push(await playShowdownGame(engine, FORMAT, g, 100));
    const backend = nativeBattleBackend(engine, { command: { bin: PY as string, prefix: [join(ROOT, "packages/native-engine-bridge/python/battle_server.py")], dex: join(DATA as string, "format", `${FORMAT}.json`), env: { PYTHONPATH: MODULE as string } }, backend_commit: COMMIT, judge: "none" });
    try {
      expect(playOnBackend(backend, FORMAT, games, 100, 4)).toEqual(reference);
    } finally {
      backend.close();
    }
  }, 600_000);
  it("is run by the command with the native flags, and plays what the Showdown command plays", async () => {
    const dir = out2();
    const start = String(nativeStart(3));
    await runEngineArm(["--engine", "native", "--games", "3", "--start", start, "--concurrency", "2", "--report", join(dir, "r.json"), "--native-python", PY as string, "--native-data", DATA as string, "--native-module", MODULE as string, "--fork-commit", COMMIT], ROOT);
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "r.json"), "utf8")));
    expect(report).toMatchObject({ arm: { id: "native-engine" }, counts: { games: 3, games_on_showdown: 0 } });
    expect(report.stages[0]?.name).toBe("native_server_wait");
    const sd = await runEngineArm(["--engine", "showdown", "--games", "3", "--start", start, "--fork-commit", COMMIT, "--report", join(dir, "sd.json")], ROOT);
    const nat = await runEngineArm(["--engine", "native", "--games", "3", "--start", start, "--concurrency", "2", "--report", join(dir, "n2.json"), "--native-python", PY as string, "--native-data", DATA as string, "--native-module", MODULE as string, "--fork-commit", COMMIT], ROOT);
    expect(nat.results).toEqual(sd.results);
  }, 600_000);
});
/**
 * The first plan index from which `count` games in a row route native, as production routes them: the plan's games run through the
 * committed routing form of the live pins' battle ledger and the engine's form table, and a game with an entity the ledger does not admit
 * (the native engine refuses some of the pool's teams) stays on Showdown, so both arms play the games that go native. The share of
 * routed games in the first 100 stays above a floor, so the pick cannot quietly shrink to nothing.
 */
function nativeStart(count: number): number {
  const root = (path: string) => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
  const forms = readFormTable(JSON.parse(readFileSync(root(`fixtures/showdown/${FORMAT}/form-table.json`), "utf8")), { showdown_commit: PINNED_SHOWDOWN_COMMIT, format_id: GOLDEN_FORMAT });
  const view = routingView(readRoutingForm(readFileSync(root(nativeLedgerPath(FORMAT, "battle-form")), "utf8"), { showdown_commit: PINNED_SHOWDOWN_COMMIT }));
  const seed = freshSeed({ backend_commit: COMMIT, backend_format: NATIVE_BATTLE_FORMAT });
  const native = Array.from({ length: 100 }, (_, i) => {
    const game = plannedGame(seed, pool, i);
    return routeEntities(view, "native", routingEntities({ teams: { p1: game.teams.p1, p2: game.teams.p2 } } as never, forms)).route === "native";
  });
  expect(native.filter(Boolean).length, "the games of the plan that route native").toBeGreaterThanOrEqual(50);
  const first = native.findIndex((_, i) => native.slice(i, i + count).length === count && native.slice(i, i + count).every(Boolean));
  expect(first, `${count} native-routed games in a row`).toBeGreaterThanOrEqual(0);
  return first;
}
const out2 = (): string => mkdtempSync(join(tmpdir(), "engine-arm-native-"));
