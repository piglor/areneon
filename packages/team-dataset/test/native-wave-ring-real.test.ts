// The ADR-034 path against the in-process path on the real engine (#1683): the same wave request played by one Python wave host process and by the per-GPU
// inference service with Rust game workers gives the same records, byte for byte (an untrained pair on the CPU, one row per replay so the forwards are
// row-invariant by construction). Needs what the real-host test needs plus the Python-free worker binary (`make native-loop-worker`, ARENEON_WAVE_WORKER). The
// `ninjask` CI job that builds the worker sets all of them and requires them (ARENEON_REQUIRE_NINJASK=1); elsewhere the suite is skipped.
import { randomBytes } from "node:crypto";
import { existsSync, readdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, type GamePlan, loadEngine, type PokemonSet } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { WaveEvent, WaveHost } from "../src/native-wave-host.ts";
import { processWaveHost } from "../src/native-wave-process.ts";
import { ringWaveHost } from "../src/native-wave-ring.ts";
import { buildWaveRequest, type WaveRequest } from "../src/native-wave-request.ts";

const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const python = process.env.ARENEON_WAVE_HOST_PYTHON;
const modulePath = process.env.ARENEON_LOOP_PY_PATH;
const data = process.env.ARENEON_NINJASK_DATA;
const worker = process.env.ARENEON_WAVE_WORKER;
const available = python !== undefined && modulePath !== undefined && data !== undefined && worker !== undefined && existsSync(worker);
if (!available && process.env.ARENEON_REQUIRE_NINJASK === "1") throw new Error("ARENEON_REQUIRE_NINJASK=1: ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH, ARENEON_NINJASK_DATA and ARENEON_WAVE_WORKER (a built worker) are needed");

/** The service's `--environment-dir` is the driver's temporary directory. The service is started through a shell that appends each one to a file the test owns, so the test checks exactly the directories it made (a test running beside it makes others). */
const traceFile = join(tmpdir(), `ring-trace-${randomBytes(6).toString("hex")}`);
const TRACE = 'for a; do [ "$p" = --environment-dir ] && printf "%s\\n" "$a" >> "$RING_TRACE"; p=$a; done; exec "$@"';
const traced = (args: string[]): { command: string; args: string[] } => ({ command: "/bin/sh", args: ["-c", TRACE, "sh", python as string, ...args] });
const madeDirectories = (): string[] => (existsSync(traceFile) ? readFileSync(traceFile, "utf8").split("\n").filter((line) => line !== "") : []);

const GAMES = 6;
const FORMAT = ACTIVE_FORMAT;
let dir: string;
let teams: PokemonSet[][];
let plan: GamePlan[];

const env = { ...process.env, RING_TRACE: traceFile, PYTHONPATH: [modulePath, process.env.PYTHONPATH].filter((p): p is string => p !== undefined && p !== "").join(delimiter) };
const shared = ["--dex", `${data}/format/${FORMAT}.json`, "--seeded-config", root("fixtures/native-loop/wave-host-tiny.json"), "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4", "--device", "cpu"];
const inProcess = (): WaveHost => processWaveHost({ command: python as string, args: ["-m", "areneon_ml.native_play.wave_host", ...shared], env, cwd: root(".") });
const runIds: string[] = [];
const ring = (workers: number): WaveHost => ringWaveHost({ run_id: () => (runIds[runIds.length] = randomBytes(8).toString("hex")), ...traced(["-m", "areneon_ml.native_play.service", "--worker-bin", worker as string, "--root", root("."), ...shared]), workers, env, cwd: root(".") });
const requestAt = (path: string): WaveRequest =>
  buildWaveRequest({ engine: loadEngine(), teams, team_hashes: ["a".repeat(64), "b".repeat(64)], plan, ctx: { generation: 1, attempt: 1, ledger_hash: "ledger" }, policy_id: `policy:${"c".repeat(64)}`, threads: 2, sampling: { mode: "argmax", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: path });
const play = async (host: WaveHost, wave: WaveRequest): Promise<WaveEvent[]> => {
  const got: WaveEvent[] = [];
  for await (const event of host.play(wave)) got.push(event);
  return got;
};
/** The record and forfeit lines of an answer in plan order, as the bytes the host wrote. */
const lines = (got: WaveEvent[]): string[] =>
  got
    .filter((event) => event.kind === "record" || event.kind === "forfeit")
    .map((event) => (event.kind === "record" ? { index: event.record.plan_index, text: JSON.stringify(event) } : { index: (event as Extract<WaveEvent, { kind: "forfeit" }>).forfeit.plan_index, text: JSON.stringify(event) }))
    .sort((a, b) => a.index - b.index)
    .map((line) => line.text);

describe.skipIf(!available)("the inference service with Rust workers against the in-process wave host", () => {
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "wave-ring-"));
    const engine = loadEngine();
    teams = ["legal-synthetic.txt", "legal-opponent.txt"].map((file) => engine.sim.Teams.import(readFileSync(root(`fixtures/teams/${FORMAT}/${file}`), "utf8")) as PokemonSet[]);
    plan = Array.from({ length: GAMES }, (_, game) => ({ game, seed: `sodium,${String(game + 1).padStart(32, "0")}`, teams: { p1: game % 2, p2: (game + 1) % 2 }, opponent: "self", policy_seat: "both", baseline_seed: 0 }));
  }, 120_000);
  afterAll(() => {
    rmSync(dir, { recursive: true, force: true });
    rmSync(traceFile, { force: true });
  });

  it("plays the same records for one worker and for three, as the in-process host does", async () => {
    const reference = await play(inProcess(), requestAt(join(dir, "in-process", "inference-env.json")));
    expect(lines(reference)).toHaveLength(GAMES);
    for (const workers of [1, 3]) {
      const got = await play(ring(workers), requestAt(join(dir, `ring-${workers}`, "inference-env.json")));
      expect(lines(got)).toEqual(lines(reference));
      const done = got[got.length - 1] as Extract<WaveEvent, { kind: "done" }>;
      expect(done.kind).toBe("done");
      expect(done.games).toBe(GAMES);
      expect(existsSync(join(dir, `ring-${workers}`, "inference-env.json"))).toBe(true);
      const own = join(dir, `ring-${workers}`);
      // no temporary file of the concurrent writers; the workers' played priors are the only other entry, one file for each worker that played
      expect(readdirSync(own).filter((name) => name !== "rescore-priors")).toEqual(["inference-env.json"]);
      const priors = readdirSync(join(own, "rescore-priors"), { recursive: true, encoding: "utf8" }).filter((name) => name.endsWith(".jsonl"));
      expect(priors.length).toBeGreaterThanOrEqual(1);
      expect(priors.length).toBeLessThanOrEqual(workers);
      for (const name of priors) expect(readFileSync(join(own, "rescore-priors", name), "utf8").split("\n")[0]).toBe('{"format":"native-priors/1"}');
    }
    // The service holds its rings as anonymous descriptors, so none ever has a name in /dev/shm; the driver's temporary directory are gone after the attempts.
    expect(runIds).toHaveLength(2);
    expect(readdirSync("/dev/shm").filter((name) => runIds.some((id) => name.startsWith(`areneon-ring-${id}-`)))).toEqual([]);
    const made = madeDirectories();
    expect(made.length).toBeGreaterThan(0);
    expect(made.filter((directory) => existsSync(directory))).toEqual([]); // the driver's temporary directories this test made are gone
  }, 600_000);
});
