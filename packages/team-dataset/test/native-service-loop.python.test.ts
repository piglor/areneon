// The training loop on its inference service, end to end on the real engine: `python -m areneon_ml.loop run --native-wave --native-workers N` plays, trains and
// commits three generations on ONE service and its Rust workers, and the run is compared with the same run whose every generation is played by a fresh process and a
// fresh service, with a run killed in its second generation and started again, and with a run whose service is killed. A run whose pair reads the opponent sheet goes on until its audit is sampled. The network is untrained and small, on the CPU.
//
// What must be the same bytes: every checkpoint, and every file of every generation but three. `inference-env.json` names the checks that vouched for the weights
// (`r_inv.report_sha256`, a chain over the service's life), `served-weights.json` holds the digest a long-lived service gave, and `manifest.json` hashes both: those
// three are compared with exactly these entries set aside.
//
// Needs what `native-wave-e2e.test.ts` needs, with the built worker (`ARENEON_WAVE_WORKER`). The workflow
// `native-service-loop.yml` sets them and requires them (ARENEON_REQUIRE_NINJASK=1); elsewhere the suite is skipped.
import { type ChildProcess, spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, activeFormatSample, engineDataPath, goldenTeamVocabulary, loadEngine, PHASE_LOG_ENV, resolveFormat } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { HAVE_NATIVE, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { splitGames } from "../src/run-archive-without-games.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const FORMAT = ACTIVE_FORMAT;
const python = process.env.ARENEON_WAVE_HOST_PYTHON;
const loopPy = process.env.ARENEON_LOOP_PY_PATH;
const ledgerPath = process.env.ARENEON_NATIVE_LEDGER;
const data = process.env.ARENEON_NINJASK_DATA;
const worker = process.env.ARENEON_WAVE_WORKER;
const ENGINE_DATA = engineDataPath(ACTIVE_FORMAT);
const available = HAVE_NATIVE && python !== undefined && loopPy !== undefined && data !== undefined && worker !== undefined && existsSync(worker) && ledgerPath !== undefined && existsSync(ledgerPath);
if (!available && REQUIRED) throw new Error("ARENEON_REQUIRE_NINJASK=1: the native module, ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH, ARENEON_WAVE_WORKER (a built worker) and ARENEON_NATIVE_LEDGER (a fetched ledger) are needed");

const GAMES = 12;
const WORKERS = 2;
const GENERATIONS = 3;
/** The first generation whose tensor audit is sampled (five clean ones before it are audited in full), and the sample's stride in games. */
const SAMPLED_FROM = 6;
const SAMPLE_STRIDE = 13;
/** The files whose bytes say which service played, compared apart. */
const SERVICE_FILES = ["inference-env.json", "served-weights.json", "manifest.json"];
const gen = (n: number): string => `g${String(n).padStart(6, "0")}`;
const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;

/** Every file below a directory, by its relative path. */
const filesOf = (directory: string): Map<string, Buffer> =>
  new Map(
    readdirSync(directory, { recursive: true, encoding: "utf8" })
      .filter((name) => statSync(join(directory, name)).isFile())
      .sort()
      .map((name) => [name, readFileSync(join(directory, name))]),
  );

interface Seen {
  pid: number;
  command: string;
}
/** The live processes below `root` (zombies left out): the play session, the service, its workers and the policy workers of a driver. */
function below(root: number): Seen[] {
  const all = readdirSync("/proc").filter((name) => /^\d+$/.test(name)).flatMap((name) => {
    try {
      const fields = readFileSync(`/proc/${name}/stat`, "utf8").replace(/^.*\) /s, "").split(" ");
      return fields[0] === "Z" ? [] : [{ pid: Number(name), parent: Number(fields[1]), command: readFileSync(`/proc/${name}/cmdline`, "utf8").replaceAll("\0", " ") }];
    } catch {
      return []; // it ended while it was read
    }
  });
  const found: Seen[] = [];
  for (let parents = new Set([root]); parents.size > 0; ) {
    const children = all.filter((process_) => parents.has(process_.parent));
    found.push(...children);
    parents = new Set(children.map((child) => child.pid));
  }
  return found;
}
/** What a process runs; empty once it has ended. */
const commandOf = (pid: number): string => {
  try {
    return readFileSync(`/proc/${pid}/cmdline`, "utf8").replaceAll("\0", " ");
  } catch {
    return "";
  }
};
const alive = (seen: readonly Seen[]): Seen[] => seen.filter(({ pid, command }) => command !== "" && commandOf(pid) === command);
const isService = (seen: Seen): boolean => seen.command.includes("areneon_ml.native_play.service");
/** A play process that another one started. */
const isUnit = (seen: Seen): boolean => seen.command.includes("play-generation.ts") && !seen.command.includes("--native-units");
/** A policy worker on the CPU: the one of the routed games, or one that scores a sample of the decisions again. */
const isPolicyWorker = (seen: Seen): boolean => seen.command.includes("areneon_ml.worker ");
/** A native engine that plays the shadow check's games again: one for the play process, or one for each of its replay threads. */
const isReplayEngine = (seen: Seen): boolean => seen.command.includes("battle_server.py");
const isPlayWorker = (seen: Seen): boolean => seen.command.startsWith(worker as string);
interface CheckProcesses {
  policyWorkers: number;
  replayEngines: number;
}
const pause = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms));

describe.skipIf(!available)("the training loop on one inference service for the run", () => {
  let dir: string;
  let config: string;
  let persistent: string;
  let service: string;
  /** The most processes of its two checks the persistent run had at one time. */
  let wholeChecks: CheckProcesses;

  const start = (runDir: string, extra: readonly string[] = [], command = service, generations = GENERATIONS, from = config, guard: readonly string[] = ["--no-memory-guard"], env: NodeJS.ProcessEnv = {}): { child: ChildProcess; ended: Promise<{ code: number | null; signal: string | null; stderr: string }> } => {
    const child = spawn(
      python as string,
      [
        "-I", "-m", "areneon_ml.loop", "run", "--config", from, "--run-dir", runDir, "--engine-data", ENGINE_DATA, "--generations", String(generations), "--node", process.execPath,
        "--worker-python", python as string, "--backend-ledger", ledgerPath as string, "--native-wave", "--native-workers", String(WORKERS), "--native-threads", "2",
        // The guard counts with a real network on a GPU, 4 GiB for its service alone. This one is tiny and on the CPU, and a runner's free memory is just at that sum.
        ...guard, ...extra,
      ],
      // A cache of the run's own: its events say which gate each generation took.
      { cwd: ROOT, env: { ...process.env, ARENEON_WAVE_SERVICE_COMMAND: command, ARENEON_RINV_CACHE: `${runDir}-cache`, ...env }, detached: true, stdio: ["ignore", "ignore", "pipe"] },
    );
    let stderr = "";
    child.stderr?.on("data", (chunk: Buffer) => (stderr = `${stderr}${chunk.toString()}`.slice(-8000)));
    return { child, ended: new Promise((resolve) => child.once("exit", (code, signal) => resolve({ code, signal, stderr }))) };
  };
  const run = async (runDir: string, ...extra: string[]): Promise<void> => {
    const { code, stderr } = await start(runDir, extra).ended;
    expect(code, stderr).toBe(0);
  };
  /** Waits for a started run to end well; the most policy workers and replay engines it had at one time. */
  const mostOfChecks = async ({ child, ended }: ReturnType<typeof start>): Promise<CheckProcesses> => {
    let over = false;
    void ended.then(() => (over = true));
    const most: CheckProcesses = { policyWorkers: 0, replayEngines: 0 };
    while (!over) {
      const seen = below(child.pid as number);
      most.policyWorkers = Math.max(most.policyWorkers, seen.filter(isPolicyWorker).length);
      most.replayEngines = Math.max(most.replayEngines, seen.filter(isReplayEngine).length);
      await pause(50);
    }
    const { code, stderr } = await ended;
    expect(code, stderr).toBe(0);
    return most;
  };
  /** Starts a run and waits until its second generation is in play on the service; the processes of the driver then. */
  const intoGenerationTwo = async (runDir: string, ...extra: string[]): Promise<ReturnType<typeof start> & { seen: Seen[] }> => {
    const started = start(runDir, extra);
    const deadline = Date.now() + 900_000;
    while (!existsSync(join(runDir, "generations", `.${gen(2)}.partial`))) {
      if (started.child.exitCode !== null) throw new Error(`the run ended before its second generation: ${(await started.ended).stderr}`);
      if (Date.now() > deadline) throw new Error("the run never reached its second generation");
      await pause(20);
    }
    return { ...started, seen: below(started.child.pid as number) };
  };
  const goneSoon = async (seen: readonly Seen[]): Promise<void> => {
    for (let round = 0; round < 300 && alive(seen).length > 0; round++) await pause(100);
    expect(alive(seen)).toEqual([]);
  };
  /** The reload gates of a run, in order: `<generation> <kind>`. */
  const gateEvents = (runDir: string): { generation: number; gate: string; start_checks?: string; passed: boolean; pid: number }[] =>
    [...filesOf(`${runDir}-cache`).values()]
      .flatMap((file) => file.toString("utf8").split("\n"))
      .filter((line) => line.includes('"reload_gate"'))
      .map((line) => JSON.parse(line) as { generation: number; gate: string; start_checks?: string; passed: boolean; pid: number });
  /** The service processes of a run, in order: each one records once that its environment was checked. */
  const serviceStarts = (runDir: string): number[] =>
    [...filesOf(`${runDir}-cache`).values()]
      .flatMap((file) => file.toString("utf8").split("\n"))
      .filter((line) => line.includes('"kind":"rinv_cache"'))
      .map((line) => (JSON.parse(line) as { pid: number }).pid);
  /** What the first gate after each start of a service said of the start's own checks: they stand, or why they do not. */
  const startChecks = (runDir: string): string[] => gateEvents(runDir).flatMap(({ generation, start_checks }) => (start_checks === undefined ? [] : [`${generation} ${start_checks}`]));
  /** A service that finds the results of an earlier one in the run's cache takes them over and measures nothing in full. */
  const NOT_MEASURED = "the start did not measure and pass both";
  const gates = (runDir: string): string[] =>
    gateEvents(runDir)
      .map((event) => `${event.generation} ${event.gate}${event.passed ? "" : " failed"}`);

  /** Holds a run to the persistent one (or to `reference`), but for the three files that say which service played; `workers`: its game workers, which the environment names. */
  const sameRun = (other: string, workers = WORKERS, reference = persistent): void => {
    const checkpoints = (runDir: string): Map<string, Buffer> => filesOf(join(runDir, "checkpoints"));
    expect([...checkpoints(other).keys()]).toEqual([...checkpoints(reference).keys()]);
    for (const [name, bytes] of checkpoints(reference)) expect(checkpoints(other).get(name)?.equals(bytes), name).toBe(true);
    for (let g = 0; g <= GENERATIONS; g++) {
      const [a, b] = [reference, other].map((runDir) => join(runDir, "generations", gen(g))) as [string, string];
      const [ours, theirs] = [filesOf(a), filesOf(b)];
      expect([...theirs.keys()], gen(g)).toEqual([...ours.keys()]);
      for (const [name, bytes] of ours) if (!SERVICE_FILES.includes(name)) expect(theirs.get(name)?.equals(bytes), `${gen(g)} ${name}`).toBe(true);
      const plain = (directory: string): unknown => {
        const found = json<{ files: Record<string, string> }>(directory, "manifest.json");
        return { ...found, files: Object.fromEntries(Object.entries(found.files).filter(([name]) => !SERVICE_FILES.includes(name))) };
      };
      expect(plain(b), `${gen(g)} manifest`).toEqual(plain(a));
      if (g === 0) continue;
      const environment = (directory: string): unknown => {
        const found = json<{ r_inv: object }>(directory, "inference-env.json");
        return { ...found, r_inv: { ...found.r_inv, report_sha256: "" } };
      };
      expect(environment(b), `${gen(g)} environment`).toEqual({ ...(environment(a) as object), workers });
      const served = (directory: string): unknown => {
        const { preview, battle } = json<{ preview: { id: string }; battle: { id: string } }>(directory, "served-weights.json");
        return { preview: preview.id, battle: battle.id };
      };
      expect(served(b), `${gen(g)} weights`).toEqual(served(a));
    }
  };

  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), "areneon-service-loop-"));
    const engine = loadEngine();
    const ledger = readAdmissionLines(readFileSync(ledgerPath as string, "utf8"), { showdown_commit: engine.commit });
    const source = join(DATASETS_DIR(FORMAT), "fixtures-v1");
    const tiny = activeFormatSample(json<{ generation: Record<string, unknown>; seeds: Record<string, unknown>; model: { encoder: object } }>(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"));
    const backends = [{ kind: "battle-native", backend_format: ledger.backend.backend_format, backend_commit: ledger.backend.backend_commit, admission_hash: admissionHash(ledger), routing_format: 2, tier: ledger.tier }];
    config = join(dir, "config.json");
    writeFileSync(
      config,
      JSON.stringify({
        ...tiny,
        seeds: { ...tiny.seeds, run_key: "native-service-loop" },
        // As many moves as a real run's network reads: a Pokemon can show more than its own four (Transform, Mimic), and the sample's network takes only those.
        model: { ...tiny.model, encoder: { ...tiny.model.encoder, max_moves: 8 } },
        ...(ledger.tier === "provisional" ? { experiment_arm: true } : {}),
        team_dataset: { path: source, dataset_hash: verifiedDatasetHash(engine, source, FORMAT) },
        generation: { ...tiny.generation, games: GAMES, max_turns: 100, backends },
      }),
    );
    service = JSON.stringify([
      "env", `PYTHONPATH=${loopPy}`, python as string, "-m", "areneon_ml.native_play.service", "--worker-bin", worker as string, "--dex", `${data}/format/${FORMAT}.json`, "--root", ROOT,
      "--engine-data", ENGINE_DATA, "--device", "cpu", "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4",
    ]);
    persistent = join(dir, "persistent");
    wholeChecks = await mostOfChecks(start(persistent));
  }, 1_800_000);
  afterAll(() => {
    if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
  });

  it("plays native games in every generation, with each generation's own weights, on one service", () => {
    const served = [1, 2, 3].map((g) => json<Record<"preview" | "battle", { id: string; served_weights_digest?: string }>>(persistent, "generations", gen(g), "served-weights.json"));
    for (const [index, found] of served.entries()) {
      const before = json<{ checkpoints: { preview: string; battle: string } }>(persistent, "generations", gen(index), "manifest.json").checkpoints;
      expect({ preview: found.preview.id, battle: found.battle.id }).toEqual({ preview: before.preview, battle: before.battle });
      expect(found.battle.served_weights_digest).toMatch(/^[0-9a-f]{64}$/);
      const { native } = json<{ native: { native_games: number; divergences: number } }>(persistent, "generations", gen(index + 1), "league-run.json");
      expect(native.native_games).toBeGreaterThanOrEqual(WORKERS);
      expect(native.divergences).toBe(0);
    }
    expect(new Set(served.map((found) => found.battle.id)).size).toBe(GENERATIONS); // the learner moved the weights each time
    // This service measured both checks in full at its start, on the weights of the first generation: they are not made twice.
    expect(gates(persistent)).toEqual(["1 probe", "2 probe", "3 probe"]);
    expect(startChecks(persistent)).toEqual(["1 stand"]);
    // One process gave all three: the service outlived the learner's phases between them.
    expect(new Set(gateEvents(persistent).map((event) => event.pid)).size).toBe(1);
    expect(serviceStarts(persistent)).toHaveLength(1);
    expect(json(persistent, "native", "host.json")).toEqual({ format: "native-host/1", hosts: [{ from_generation: 1, host: "service" }] });
  });

  it("holds no file that storing the run without its games would not know", () => {
    for (let g = 0; g <= GENERATIONS; g++) {
      const { stored, games } = splitGames([...filesOf(join(persistent, "generations", gen(g))).keys()]);
      expect(stored).toContain("manifest.json");
      expect(games.includes("stream.jsonl"), gen(g)).toBe(g > 0);
    }
  });

  it("gives the bytes of the run that starts a play process and a service for each generation", async () => {
    const fresh = join(dir, "fresh");
    await run(fresh, "--per-generation-process");
    sameRun(fresh);
    // It is a comparison only if this run did play with a service of its own for each generation.
    expect(json(fresh, "native", "host.json")).toEqual({ format: "native-host/1", hosts: [{ from_generation: 1, host: "service-per-generation" }] });
    expect(new Set(serviceStarts(fresh)).size).toBe(GENERATIONS);
    expect(json<{ battle: object }>(fresh, "generations", gen(1), "served-weights.json").battle).not.toHaveProperty("served_weights_digest");
  }, 1_800_000);

  it("gives the bytes of the run with the workers and engine threads of either settings file for an L4", async () => {
    // By their numbers: a service held to a settings file plays on a GPU only.
    const threads: number[] = [];
    for (const name of ["colab-l4-6-writers-v3", "colab-l4-6-writers-6-threads-v3"]) {
      const { native_workers, native_threads } = json<{ native_workers: number; native_threads: number }>(ROOT, "config/native-play", `${name}.json`);
      const played = join(dir, name);
      await run(played, "--native-workers", String(native_workers), "--native-threads", String(native_threads));
      sameRun(played, native_workers);
      threads.push(json<{ wave: { threads: { rust: number } } }>(played, "native", `${gen(1)}.json`).wave.threads.rust);
    }
    expect(threads).toEqual([2, 6]);
  }, 1_800_000);

  it("runs the two checks after the games at once, each in two parts, to the same bytes, with the memory guard on", async () => {
    const split = join(dir, "split-checks");
    // One game worker and two parts: with more of either the guard's sum is above the free memory of the smaller of CI's runners. A runner it does not fit fails here, in the guard's words.
    const most = await mostOfChecks(start(split, ["--native-workers", "1", "--parallel-checks", "--check-processes", "2"], service, GENERATIONS, config, []));
    sameRun(split, 1);
    expect(serviceStarts(split)).toHaveLength(1);
    // Both checks had two parts beside each other: one more worker that scores and one more engine that replays than in the run whose checks are whole.
    expect(wholeChecks.policyWorkers).toBeGreaterThan(0);
    expect(wholeChecks.replayEngines).toBeGreaterThan(0);
    expect(most).toEqual({ policyWorkers: wholeChecks.policyWorkers + 1, replayEngines: wholeChecks.replayEngines + 1 });
    for (const g of [1, 2, 3]) {
      const { native } = json<{ native: { shadow_games: number; divergences: number } }>(split, "generations", gen(g), "league-run.json");
      expect(native.shadow_games, gen(g)).toBeGreaterThan(1); // each of the two threads had a game to replay
      expect(native.divergences, gen(g)).toBe(0);
    }
  }, 1_800_000);

  it("loads beside the two checks after the games and checks the next pair early, to the same bytes, with the memory guard on", async () => {
    const beside = join(dir, "load-beside");
    // Whole checks, not the parts of the case above: with both, the guard's sum is above the free memory of the smaller of CI's runners.
    // One early load worker with a small budget of its own reads the training data while the checks run; the guard counts it too.
    const early = ["--early-load-workers", "1", "--early-load-mb", "64", "--load-beside-checks"];
    const { code, stderr } = await start(beside, ["--native-workers", "1", "--parallel-checks", "--early-start-check", ...early], service, GENERATIONS, config, [], { [PHASE_LOG_ENV]: `${beside}-phases` }).ended;
    expect(code, stderr).toBe(0);
    sameRun(beside, 1);
    expect(serviceStarts(beside)).toHaveLength(1);
    // The pair of every generation but the first was loaded and checked ahead of it, once, on the one service; nothing is sent after the last.
    const phases = readFileSync(`${beside}-phases`, "utf8").split("\n").filter((line) => line !== "").map((line) => (JSON.parse(line) as { phase: string }).phase);
    expect(phases.filter((phase) => phase === "reload_ahead")).toHaveLength(GENERATIONS - 1);
    expect(gates(beside)).toEqual(gates(persistent));
    for (const g of [1, 2, 3]) {
      // Episodes were ready before the load began, and the stream was read while the checks ran.
      const { early_load } = json<{ early_load: { used: number } }>(beside, "metrics", `${gen(g)}.json`);
      expect(early_load.used, gen(g)).toBeGreaterThan(0);
      expect(stderr).toMatch(new RegExp(`generation ${g}: early load: .*loaded beside the checks`));
    }
  }, 1_800_000);

  it("plays the next round while one is checked and trained on, to the bytes of the run in order, also after a kill between the two", async () => {
    const behind = join(dir, "behind.json");
    const plain = json<{ ppo: object }>(config);
    writeFileSync(behind, JSON.stringify({ ...plain, ppo: { ...plain.ppo, rounds_behind: 1 } }));
    /** The rounds whose play had written a file while the round before them was not committed yet. */
    const watch = async (runDir: string, { child, ended }: ReturnType<typeof start>, kill?: number): Promise<number[]> => {
      const early = new Set<number>();
      const left: Seen[] = [];
      while (child.exitCode === null && child.signalCode === null) {
        for (let g = 2; g <= GENERATIONS; g++) {
          let begun = false;
          try {
            begun = readdirSync(join(runDir, "generations", `.${gen(g)}.partial`)).length > 0;
          } catch {
            // not there, or committed since
          }
          if (!begun || existsSync(join(runDir, "generations", gen(g - 1)))) continue;
          early.add(g);
          if (g !== kill || child.killed) continue;
          left.push(...below(child.pid as number)); // what the driver started must end by itself
          child.kill("SIGKILL");
        }
        await pause(5);
      }
      const { code, stderr } = await ended;
      await goneSoon(left);
      if (kill === undefined) expect(code, stderr).toBe(0);
      expect(stderr).not.toContain("is played again");
      return [...early].sort();
    };
    const inOrder = join(dir, "behind-in-order");
    expect(await watch(inOrder, start(inOrder, [], service, GENERATIONS, behind))).toEqual([]);
    const flags = ["--next-round-early", "--parallel-checks", "--early-load-workers", "1", "--early-load-mb", "64", "--load-beside-checks", "--train-beside-checks", "--hash-beside-training"];
    const together = join(dir, "side-by-side");
    expect(await watch(together, start(together, flags, service, GENERATIONS, behind))).toEqual([2, 3]);
    sameRun(together, WORKERS, inOrder);
    expect(serviceStarts(together)).toHaveLength(1);
    expect(gateEvents(together).every((event) => event.passed)).toBe(true);
    for (const g of [1, 2, 3]) expect(json<{ native: { native_games: number } }>(together, "generations", gen(g), "league-run.json").native.native_games, gen(g)).toBeGreaterThanOrEqual(WORKERS);

    const killed = join(dir, "side-by-side-killed");
    // With everything that keeps threads, processes and memory from round to round or has more games and calls on the way.
    const loading = ["--train-before-stream", "--hand-over-early", "--keep-loaders", "--share-loader-memory"];
    const more = [...flags, ...loading, "--early-checks", "--writer-threads", "--keep-writer-threads", "--all-games-at-once", "--halves-go-on", "--calls-ahead", "2"];
    const first = start(killed, more, service, GENERATIONS, behind);
    await watch(killed, first, 3);
    expect(first.child.signalCode).toBe("SIGKILL");
    expect(existsSync(join(killed, "generations", gen(2)))).toBe(false);
    await watch(killed, start(killed, more, service, GENERATIONS, behind));
    sameRun(killed, WORKERS, inOrder);
  }, 2_400_000);

  it("gives the same bytes after a kill in the second generation and a new start, which takes the full gate; nothing outlives the kill", async () => {
    const killed = join(dir, "killed");
    const { child, ended, seen } = await intoGenerationTwo(killed);
    expect(seen.some(isService)).toBe(true);
    expect(seen.filter(isPlayWorker)).toHaveLength(WORKERS);
    process.kill(child.pid as number, "SIGKILL"); // the driver alone: what it started must end by itself
    expect((await ended).signal).toBe("SIGKILL");
    await goneSoon(seen);
    expect(existsSync(join(killed, "generations", gen(2)))).toBe(false);
    const before = gates(killed).length;
    await run(killed);
    sameRun(killed);
    expect(gates(killed).slice(before)).toEqual(["2 full", "3 probe"]);
    expect(startChecks(killed)).toEqual(["1 stand", `2 ${NOT_MEASURED}`]);
  }, 1_800_000);

  /** Waits until both shares of the second generation are in play, each unit's service reloaded; the units of the driver then. */
  const intoSharesOfTwo = async (runDir: string): Promise<Awaited<ReturnType<typeof intoGenerationTwo>> & { units: Seen[] }> => {
    const started = await intoGenerationTwo(runDir, "--native-units", "2");
    const partial = join(runDir, "generations", `.${gen(2)}.partial`);
    const given = (): number => {
      try {
        return readdirSync(partial, { recursive: true, encoding: "utf8" }).filter((name) => /units\/exchange\/shares\/2\/1\/\d+\/0\/files\/episodes$/.test(name)).length;
      } catch {
        return 0; // a file went while the tree was read
      }
    };
    for (const deadline = Date.now() + 300_000; given() < 2; await pause(5)) {
      if (started.child.exitCode !== null || Date.now() > deadline) throw new Error(`the shares were never played: ${started.child.exitCode === null ? "too slow" : (await started.ended).stderr}`);
    }
    const seen = below(started.child.pid as number);
    return { ...started, seen, units: seen.filter(isUnit) };
  };
  interface PlayedByUnits {
    committed_attempt: number;
    events: { kind: string; cause: string; attempt: number }[];
    units: { attempt: number; share: number; unit: number; issued: number; summary: unknown }[];
  }
  const summaryOf = (runDir: string, generation: number): PlayedByUnits => json<PlayedByUnits>(runDir, "native", `${gen(generation)}.json`);

  it("gives the same bytes when several play units share every generation, and their number changes at a new start", async () => {
    const shared = join(dir, "units");
    const first = await start(shared, ["--native-units", "3"], service, 1).ended;
    expect(first.code, first.stderr).toBe(0);
    await run(shared, "--native-units", "2");
    sameRun(shared);
    for (const [g, units] of [[1, 3], [2, 2], [3, 2]] as const) {
      const found = summaryOf(shared, g);
      expect([found.committed_attempt, found.events], gen(g)).toEqual([1, []]);
      expect(found.units.map(({ share, issued }) => [share, issued]).sort(), gen(g)).toEqual(Array.from({ length: units }, (_, share) => [share, 1]));
    }
    // Each unit has a service of its own for its whole life.
    expect(new Set(serviceStarts(shared)).size).toBe(3 + 2);
  }, 1_800_000);

  it("gives the same bytes when a play unit is killed while it plays its share, and leaves no process behind", async () => {
    const lost = join(dir, "lost-unit");
    const { ended, seen, units } = await intoSharesOfTwo(lost);
    expect(units).toHaveLength(2);
    process.kill((units[0] as Seen).pid, "SIGKILL");
    const { code, stderr } = await ended;
    expect(code, stderr).toBe(0);
    sameRun(lost);
    const found = summaryOf(lost, 2);
    expect(found.committed_attempt).toBe(1);
    expect(found.units.map(({ issued }) => issued).sort()).toEqual([1, 2]);
    await goneSoon(seen);
  }, 1_800_000);

  it("gives the same bytes when the process that started the units is killed: they end with it, and a new start plays the generation again", async () => {
    const orphans = join(dir, "orphan-units");
    const { ended, seen, units } = await intoSharesOfTwo(orphans);
    const [launcher] = seen.filter(({ command }) => command.includes("play-generation.ts") && command.includes("--native-units"));
    expect(units).toHaveLength(2);
    process.kill((launcher as Seen).pid, "SIGKILL");
    expect((await ended).code).toBe(4);
    await goneSoon(seen);
    await run(orphans, "--native-units", "2");
    sameRun(orphans);
  }, 1_800_000);

  it("stops when the inference service of one unit dies in its share, and a new start of the run goes on natively", async () => {
    const failed = join(dir, "failed-unit");
    const { ended, seen, units } = await intoSharesOfTwo(failed);
    const hosts = below((units[0] as Seen).pid).filter(isService);
    expect(hosts.length).toBeGreaterThan(0);
    for (const { pid } of hosts) process.kill(pid, "SIGKILL");
    const { code, stderr } = await ended;
    expect(code, stderr).toBe(4);
    expect(stderr).toContain("the native host failed: ");
    await goneSoon(seen);
    await run(failed, "--native-units", "2");
    sameRun(failed);
  }, 1_800_000);

  it("plays nothing with a program that is not the worker, and leaves no process behind", async () => {
    const wrong = join(dir, "wrong-worker");
    const command = JSON.stringify((JSON.parse(service) as string[]).map((item) => (item === worker ? "/bin/true" : item)));
    const { child, ended } = start(wrong, [], command);
    const seen = new Map<number, Seen>();
    while (child.exitCode === null && child.signalCode === null) {
      // A process that is ending has no command line for a moment before it is a zombie: that look must not replace what the process was.
      for (const found of below(child.pid as number)) if (found.command !== "") seen.set(found.pid, found);
      await pause(200);
    }
    const { code, stderr } = await ended;
    expect(code, stderr).toBe(4);
    // The service was started: it records its environment check before it starts its workers, so this does not depend on a look at the right moment.
    const recorded = serviceStarts(wrong);
    expect(recorded, stderr).toHaveLength(1);
    await goneSoon([...seen.values()]);
    // Also when no look met it: nothing with its number is a service any more.
    expect(recorded.filter((pid) => isService({ pid, command: commandOf(pid) }))).toEqual([]);
    expect(existsSync(join(wrong, "generations", gen(1)))).toBe(false);
    // The same with a service for each generation: a wrong set-up never turns into a run on Showdown.
    const each = join(dir, "wrong-worker-each");
    const again = await start(each, ["--per-generation-process"], command).ended;
    expect(again.code, again.stderr).toBe(4);
    expect(again.stderr).toContain("the native host did not start");
    expect(existsSync(join(each, "generations", gen(1)))).toBe(false);
  }, 1_800_000);

  it("goes on when its play is moved to Showdown: later generations play no native game on the service and still train and commit", async () => {
    const moved = join(dir, "moved");
    const first = await start(moved, [], service, 1).ended;
    expect(first.code, first.stderr).toBe(0);
    // The operator's own command. The way back to native is never tried here: it is the owner's decision.
    const switched = spawnSync(python as string, ["-I", "-m", "areneon_ml.loop", "switch-backend", "--run-dir", moved, "--to", "showdown"], { cwd: ROOT, encoding: "utf8" });
    expect(switched.status, switched.stderr).toBe(0);
    expect(JSON.parse(switched.stdout)).toMatchObject({ backend_mode: "showdown", from_generation: 2 });
    await run(moved);
    const nativeGames = [1, 2, 3].map((g) => json<{ native: { native_games: number } }>(moved, "generations", gen(g), "league-run.json").native.native_games);
    expect(nativeGames[0]).toBeGreaterThan(0);
    expect(nativeGames.slice(1)).toEqual([0, 0]);
    expect(gates(moved)).toEqual(["1 probe", "2 full", "3 probe"]); // the service is there, reloaded each time, and asked nothing
    expect(startChecks(moved)).toEqual(["1 stand", `2 ${NOT_MEASURED}`]);
    expect(json<{ training_set_hash: string | null }>(moved, "generations", gen(3), "manifest.json").training_set_hash).not.toBeNull();
  }, 1_800_000);

  // The second run reads, beside the sheet, every other option the workers' encoder serves.
  it.each([
    ["audits a sheet run up to its floor over the blocks its seats were played with, in open and closed games", "sheets", {}],
    ["does the same for a pair that also reads the matchup, the recent history and the history facts", "options", { candidate_matchup: true, recent_history: true, history_facts: true }],
  ] as const)("%s", async (_name, run_name, options) => {
    // The pair reads the opponent sheet and half of its games are open. The first five generations are audited in full; the sixth is sampled, and so few
    // decisions fall under the sample's floor, so the audit adds every game the sample left out: with the sheet block, or each of them would differ.
    const engine = loadEngine();
    const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, FORMAT).manifest });
    const plain = json<{ model: { encoder: object }; seeds: object }>(config);
    const sheets = join(dir, `${run_name}.json`);
    writeFileSync(
      sheets,
      JSON.stringify({
        ...plain,
        seeds: { ...plain.seeds, run_key: `native-service-loop-${run_name}` },
        sheet_regimes: { open_format: ACTIVE_OPEN_FORMAT, closed_share_ppm: 500_000, open_only_generations: 0, closed_sheet_source: "belief" },
        model: { ...plain.model, encoder: { ...plain.model.encoder, options: { ...options, opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: features_hash } } } },
      }),
    );
    const read = join(dir, run_name);
    const { code, stderr } = await start(read, [], service, SAMPLED_FROM, sheets).ended;
    expect(code, stderr).toBe(0);
    expect(json<{ features_hash: string }>(read, "native", "sheet-config.json").features_hash).toBe(features_hash);
    for (let g = 1; g <= SAMPLED_FROM; g++) {
      const seen = json<{ committed_attempt: number; events: unknown[]; tensor_audit: { mode: string; checked: number; mismatched: number }; audit_floor: { eligible: number; required: number; sampled: number } | null }>(read, "native", `${gen(g)}.json`);
      expect([seen.committed_attempt, seen.events, seen.tensor_audit.mismatched], gen(g)).toEqual([1, [], 0]);
      expect(seen.tensor_audit.checked, gen(g)).toBeGreaterThan(0);
      expect(seen.tensor_audit.mode, gen(g)).toBe(g < SAMPLED_FROM ? "full" : "sampled");
      // The run's metrics say what the blocks of the generation cost: built by the host, built again by the writers, and loaded for the games Showdown played.
      const { sheet_cost: cost, sheet_blocks: again } = json<{ sheet_cost: Record<"blocks" | "play_ms" | "writer_ms" | "load_ms" | "total_ms", number>; sheet_blocks: { decisions: number; ms: number } }>(read, "metrics", `${gen(g)}.json`);
      expect(cost.blocks, gen(g)).toBeGreaterThanOrEqual(again.decisions);
      expect(cost.writer_ms, gen(g)).toBe(again.ms);
      expect(cost.play_ms, gen(g)).toBeGreaterThan(0);
      expect(cost.total_ms, gen(g)).toBe(cost.play_ms + cost.writer_ms + cost.load_ms);
      if (g < SAMPLED_FROM) continue;
      const floor = seen.audit_floor as NonNullable<typeof seen.audit_floor>;
      expect(floor.required).toBe(floor.eligible);
      expect(floor.sampled).toBeLessThan(floor.required);
      expect(seen.tensor_audit.checked).toBe(floor.eligible);
    }
    // The games the floor added were native ones of both regimes, and the stream carries a block for every decision.
    const last = join(read, "generations", gen(SAMPLED_FROM));
    const plan = json<{ game: number; format_id: string }[]>(last, "plan.json");
    const natives = new Set(json<{ games: { game: number; engine?: string }[] }>(last, "generation.json").games.filter((row) => row.engine === "native").map((row) => row.game));
    const formats = new Set(plan.filter((entry) => natives.has(entry.game) && entry.game % SAMPLE_STRIDE !== 0).map((entry) => entry.format_id));
    expect([...formats].sort()).toEqual([FORMAT, ACTIVE_OPEN_FORMAT].sort());
    const examples = readFileSync(join(last, "stream.jsonl"), "utf8").trimEnd().split("\n").map((line) => JSON.parse(line) as { opponent_sheet?: object });
    expect(examples.length).toBeGreaterThan(0);
    expect(examples.every((example) => example.opponent_sheet !== undefined)).toBe(true);
    expect(new Set(gateEvents(read).map((event) => event.pid)).size).toBe(1);
  }, 1_800_000);

  it("stops when the run's own service dies in play, and a new start of the run goes on natively", async () => {
    const broken = join(dir, "broken");
    const { child, ended, seen } = await intoGenerationTwo(broken);
    // From here on the service is asked for games: before, its end is a failed reload, which ends the run.
    const playing = (): boolean => {
      try {
        return readdirSync(join(broken, "generations", `.${gen(2)}.partial`), { recursive: true, encoding: "utf8" }).some((name) => /attempts\/1$/.test(name));
      } catch {
        return false; // a file went while the tree was read
      }
    };
    for (const deadline = Date.now() + 300_000; !playing(); await pause(5)) {
      if (child.exitCode !== null || Date.now() > deadline) throw new Error("the second generation was never played");
    }
    const found = seen.filter(isService);
    expect(found.length).toBeGreaterThan(0);
    for (const { pid } of found) process.kill(pid, "SIGKILL");
    const { code, stderr } = await ended;
    expect(code, stderr).toBe(4);
    expect(stderr).toMatch(/the native host failed: .*(the inference service|a worker)/);
    expect(stderr).not.toContain("the run plays on Showdown");
    await goneSoon(seen);
    await run(broken);
    const nativeGames = [1, 2, 3].map((g) => json<{ native: { native_games: number } }>(broken, "generations", gen(g), "league-run.json").native.native_games);
    expect(Math.min(...nativeGames)).toBeGreaterThan(0);
    expect(json<{ events: unknown[] }>(broken, "native", `${gen(2)}.json`).events).toEqual([]);
  }, 1_800_000);
});
