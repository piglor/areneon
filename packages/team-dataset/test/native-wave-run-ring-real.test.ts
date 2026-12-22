// The run-lifetime host against a service started for each generation, on the real stack (#1710): generations 1, 2 and 3 played one after the other on one service
// and its three Rust workers (reloaded between them), and each played again on a service started for it alone, give the same records, forfeits, counters and
// environment record, byte for byte. Three untrained pairs on the CPU, one row per replay (row-invariant forwards). Needs what the ring test needs (the built worker,
// `ARENEON_WAVE_WORKER`, and the Python of the wave host); the `ninjask` CI job sets them and requires them (ARENEON_REQUIRE_NINJASK=1); elsewhere the suite is skipped.
//
// What persists in the run host between generations, and why it cannot change an output: in the worker, the process, its mapped ring and the sequence words (transport
// only: each request's host, engine, slots, sampling streams and seeds are built from that request alone) and the reviewed tables (read-only data of the repository); in the
// service, the weights (replaced by the reload and held to their digest, then the gate), the graphs (re-staged by the reload) and the served-row samples (read by the gate
// only). The environment record differs in one field, `r_inv.report_sha256`, which a reload chains onto the start report: it is masked here and checked to differ.
import { execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, type GamePlan, loadEngine, type PokemonSet, teamFixtures } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { WaveEvent } from "../src/native-wave-host.ts";
import { buildWaveRequest, type WaveRequest } from "../src/native-wave-request.ts";
import { ringWaveHost } from "../src/native-wave-ring.ts";
import { runRingHost } from "../src/native-wave-run-ring.ts";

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
const WORKERS = 3;
const FORMAT = ACTIVE_FORMAT;
let dir: string;
let runDir: string;
let pairs: { preview: string; battle: string }[];
let teams: PokemonSet[][];

const env = { ...process.env, RING_TRACE: traceFile, PYTHONPATH: [modulePath, process.env.PYTHONPATH].filter((p): p is string => p !== undefined && p !== "").join(delimiter) };
const shared = ["--dex", `${data}/format/${FORMAT}.json`, "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4", "--device", "cpu"];
const service = ["-m", "areneon_ml.native_play.service", "--worker-bin", worker as string, "--root", root("."), ...shared];
const runIds: string[] = [];
const runId = (): string => (runIds[runIds.length] = randomBytes(8).toString("hex"));
const MAKE_PAIRS = `
import json, sys
from pathlib import Path
from areneon_ml.checkpoint.files import checkpoint_bytes, checkpoint_id
from areneon_ml.model.network import ModelConfig, init_network
from areneon_ml.native_play import setup
config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
run = Path(sys.argv[2]); (run / "checkpoints").mkdir(parents=True)
game = setup.load_game(); model = ModelConfig.from_dict(config["model"]); out = []
for g in (1, 2, 3):
    ids = {}
    for role, offset in (("preview", 5), ("battle", 6)):
        blob = checkpoint_bytes(init_network(role, game, model, 100 * g + offset), game)
        ids[role] = checkpoint_id(blob); (run / "checkpoints" / (ids[role] + ".safetensors")).write_bytes(blob)
    out.append(ids)
print(json.dumps(out))
`;
const requestFor = (generation: number, path: string): WaveRequest => {
  const plan: GamePlan[] = Array.from({ length: GAMES }, (_, game) => ({ game, seed: `sodium,${String(generation * 100 + game + 1).padStart(32, "0")}`, teams: { p1: game % 2, p2: (game + 1) % 2 }, opponent: "self", policy_seat: "both", baseline_seed: 0 }));
  return buildWaveRequest({ engine: loadEngine(), teams, team_hashes: ["a".repeat(64), "b".repeat(64)], plan, ctx: { generation, attempt: 1, ledger_hash: "ledger" }, policy_id: `policy:${"c".repeat(64)}`, threads: 3, sampling: { mode: "sample", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: path });
};
const collect = async (host: { play(r: WaveRequest): AsyncIterable<WaveEvent> }, wave: WaveRequest): Promise<WaveEvent[]> => {
  const got: WaveEvent[] = [];
  for await (const event of host.play(wave)) got.push(event);
  return got;
};
const plan = (got: WaveEvent[]): number => (got[0]?.kind === "record" ? got[0].record.plan_index : -1);
/** The records and forfeits in plan order as the bytes the host wrote, and the done line's games and counters (its stage times are clocks). */
const bytes = (got: WaveEvent[]): { lines: string[]; done: unknown } => {
  const body = got.filter((event) => event.kind === "record" || event.kind === "forfeit");
  const key = (event: WaveEvent): number => (event.kind === "record" ? event.record.plan_index : (event as Extract<WaveEvent, { kind: "forfeit" }>).forfeit.plan_index);
  const done = got[got.length - 1] as Extract<WaveEvent, { kind: "done" }>;
  return { lines: [...body].sort((a, b) => key(a) - key(b)).map((event) => JSON.stringify(event)), done: { games: done.games, stats: done.stats } };
};
const environmentOf = (path: string): { masked: unknown; chain: string } => {
  const document = JSON.parse(readFileSync(path, "utf8")) as { r_inv: { report_sha256: string } };
  const chain = document.r_inv.report_sha256;
  return { masked: { ...document, r_inv: { ...document.r_inv, report_sha256: "" } }, chain };
};

describe.skipIf(!available)("the run-lifetime host against a service started for each generation", () => {
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "wave-run-ring-"));
    runDir = join(dir, "run");
    const engine = loadEngine();
    teams = ["legal-synthetic.txt", "legal-opponent.txt"].map((file) => engine.sim.Teams.import(teamFixtures(FORMAT).paste(file)) as PokemonSet[]);
    pairs = JSON.parse(execFileSync(python as string, ["-I", "-c", MAKE_PAIRS, root("fixtures/native-loop/wave-host-tiny.json"), runDir], { env, cwd: root("."), encoding: "utf8" })) as typeof pairs;
  }, 300_000);
  afterAll(() => {
    rmSync(dir, { recursive: true, force: true });
    rmSync(traceFile, { force: true });
  });

  it("plays generations 1, 2 and 3 on one service as a service started for each plays them, and leaves no object behind", async () => {
    const run = runRingHost({ ...traced(service), workers: WORKERS, run_dir: runDir, env, cwd: root("."), run_id: runId });
    const chains: string[] = [];
    try {
      for (const generation of [1, 2, 3]) {
        const ids = pairs[generation - 1] as { preview: string; battle: string };
        const served = await run.begin({ generation, ...ids });
        expect(served.preview).toMatch(/^[0-9a-f]{64}$/);
        const persistent = await collect(run.wave, requestFor(generation, join(dir, `run-gen${generation}`, "inference-env.json")));
        expect(plan(persistent)).toBeGreaterThanOrEqual(0);
        const fresh = ringWaveHost({ ...traced([...service, "--run-dir", runDir, "--preview", ids.preview, "--battle", ids.battle]), workers: WORKERS, env, cwd: root("."), run_id: runId });
        const reference = await collect(fresh, requestFor(generation, join(dir, `fresh-gen${generation}`, "inference-env.json")));
        expect(bytes(persistent)).toEqual(bytes(reference));
        expect(bytes(persistent).lines).toHaveLength(GAMES);
        const a = environmentOf(join(dir, `run-gen${generation}`, "inference-env.json"));
        const b = environmentOf(join(dir, `fresh-gen${generation}`, "inference-env.json"));
        expect(a.masked).toEqual(b.masked);
        expect(a.chain).not.toBe(b.chain); // the reload chains its report onto the start's: the one field that tells a run host's record from a fresh service's
        chains.push(a.chain);
        // the workers' played priors are the only other entry, one file for each worker that played
        const own = join(dir, `run-gen${generation}`);
        expect(readdirSync(own).filter((name) => name !== "rescore-priors")).toEqual(["inference-env.json"]);
        const priors = readdirSync(join(own, "rescore-priors"), { recursive: true, encoding: "utf8" }).filter((name) => name.endsWith(".jsonl"));
        expect(priors.length).toBeGreaterThanOrEqual(1);
        expect(priors.length).toBeLessThanOrEqual(WORKERS);
        for (const name of priors) expect(readFileSync(join(own, "rescore-priors", name), "utf8").split("\n")[0]).toBe('{"format":"native-priors/1"}');
      }
      expect(new Set(chains).size).toBe(3);
      // A generation with fewer native games than the run has workers: the games a service of its own size plays.
      const ids = pairs[2] as { preview: string; battle: string };
      await run.begin({ generation: 4, ...ids });
      const small = (path: string): WaveRequest => {
        const whole = requestFor(4, path);
        return { ...whole, entries: whole.entries.slice(0, 2) };
      };
      const persistent = await collect(run.wave, small(join(dir, "run-small", "inference-env.json")));
      const fresh = ringWaveHost({ ...traced([...service, "--run-dir", runDir, "--preview", ids.preview, "--battle", ids.battle]), workers: WORKERS, env, cwd: root("."), run_id: runId });
      expect(bytes(persistent)).toEqual(bytes(await collect(fresh, small(join(dir, "fresh-small", "inference-env.json")))));
      expect(bytes(persistent).lines).toHaveLength(2);
      const workersOf = (name: string): number => (JSON.parse(readFileSync(join(dir, name, "inference-env.json"), "utf8")) as { workers: number }).workers;
      expect([workersOf("run-small"), workersOf("fresh-small")]).toEqual([WORKERS, 2]);
    } finally {
      await run.close();
    }
    expect(readdirSync("/dev/shm").filter((name) => runIds.some((id) => name.startsWith(`areneon-ring-${id}-`)))).toEqual([]);
    const made = madeDirectories();
    expect(made.length).toBeGreaterThan(0);
    expect(made.filter((directory) => existsSync(directory))).toEqual([]); // the driver's temporary directories this test made are gone
  }, 1_800_000);
});
