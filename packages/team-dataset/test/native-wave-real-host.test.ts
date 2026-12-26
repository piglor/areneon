// The real wave host (`python -m areneon_ml.native_play.wave_host`, MC-8) spawned as the generation's process, on a tiny request: four self-play games on the
// pinned native engine, untrained networks on the CPU. Its records are read through the existing wave reader (`processWaveHost`, `parseWaveEvent`).
// It needs the built extension (`make native-loop-py`), the format export (`make ninjask`) and a Python with areneon-ml (CPU torch): the `ninjask` job sets
// ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH and ARENEON_NINJASK_DATA and requires them (ARENEON_REQUIRE_NINJASK=1); elsewhere the suite is skipped.
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, decodeRequestShared, enumerateCandidates, type GamePlan, loadEngine, type PokemonSet, teamFixtures, withoutTurnChoice, withWaitingSwitches } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { WaveHostError, type WaveEvent } from "../src/native-wave-host.ts";
import { processWaveHost } from "../src/native-wave-process.ts";
import { buildWaveRequest, type WaveRequest } from "../src/native-wave-request.ts";

const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const python = process.env.ARENEON_WAVE_HOST_PYTHON;
const modulePath = process.env.ARENEON_LOOP_PY_PATH;
const data = process.env.ARENEON_NINJASK_DATA;
const available = python !== undefined && modulePath !== undefined && data !== undefined;
if (!available && process.env.ARENEON_REQUIRE_NINJASK === "1") throw new Error("ARENEON_REQUIRE_NINJASK=1: ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH and ARENEON_NINJASK_DATA are needed");

const GAMES = 4;
let dir: string;
let request: WaveRequest;

const host = (extra: string[] = []) =>
  processWaveHost({
    command: python as string,
    args: ["-m", "areneon_ml.native_play.wave_host", "--dex", `${data}/format/gen9championsvgc2026regmc.json`, "--seeded-config", root("fixtures/native-loop/wave-host-tiny.json"), "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4", "--device", "cpu", ...extra],
    env: { ...process.env, PYTHONPATH: [modulePath, process.env.PYTHONPATH].filter((p): p is string => p !== undefined && p !== "").join(delimiter) },
    cwd: root("."),
  });
const play = async (wave: WaveRequest, extra: string[] = []): Promise<WaveEvent[]> => {
  const got: WaveEvent[] = [];
  for await (const event of host(extra).play(wave)) got.push(event);
  return got;
};

describe.skipIf(!available)("the real wave host process", () => {
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "wave-host-"));
    const engine = loadEngine();
    const teams = ["legal-synthetic.txt", "legal-opponent.txt"].map((file) => engine.sim.Teams.import(teamFixtures(ACTIVE_FORMAT).paste(file)) as PokemonSet[]);
    const plan: GamePlan[] = Array.from({ length: GAMES }, (_, game) => ({ game, seed: `sodium,${String(game + 1).padStart(32, "0")}`, teams: { p1: game % 2, p2: (game + 1) % 2 }, opponent: "self", policy_seat: "both", baseline_seed: 0 }));
    request = buildWaveRequest({
      engine,
      teams,
      team_hashes: ["a".repeat(64), "b".repeat(64)],
      plan,
      ctx: { generation: 1, attempt: 1, ledger_hash: "ledger" },
      policy_id: `policy:${"c".repeat(64)}`,
      threads: 2,
      sampling: { mode: "argmax", temperature_ppm: 1_000_000, truncation_min_ppm: 0 },
      inference_env_path: join(dir, "inference-env.json"),
    });
  }, 120_000);
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it("plays the games and answers a record per game, then done with its counters and stages", async () => {
    const got = await play(request);
    expect(got.map((event) => event.kind)).toEqual(["record", "record", "record", "record", "done"]);
    const records = got.filter((event): event is Extract<WaveEvent, { kind: "record" }> => event.kind === "record").map((event) => event.record);
    expect(records.map((r) => r.plan_index)).toEqual([0, 1, 2, 3]);
    for (const r of records) {
      expect(r.attempt).toBe(1);
      expect(r.ledger_hash).toBe("ledger");
      expect(r.team_indices).toEqual({ p1: r.plan_index % 2, p2: (r.plan_index + 1) % 2 });
      expect(r.decisions.length).toBeGreaterThan(0);
    }
    // Every forced switch of either seat, and no other request, has its list: the seat's own, whether or not the engine leaves out a Pokemon that is on its way.
    let forced = 0;
    for (const r of records) {
      const lists = [];
      for (const player of ["p1", "p2"] as const) {
        const lines = r.channels[player];
        let request_seq = 0;
        for (const [at, line] of lines.entries()) {
          if (!line.startsWith("|request|")) continue;
          request_seq += 1;
          const asked = decodeRequestShared(line.slice("|request|".length));
          if (asked.phase !== "forceSwitch") continue;
          const list = r.forced_lists?.find((l) => l.player === player && l.request_seq === request_seq);
          const own = r.choices.filter((c) => c.player === player);
          const of = (listed: Parameters<typeof enumerateCandidates>[0]): string[] => enumerateCandidates(listed).candidates.map((c) => c.choice);
          expect([of(withoutTurnChoice(asked)), of(withWaitingSwitches(asked, lines.slice(0, at + 1), own))]).toContainEqual(list?.offered);
          lists.push(list);
        }
      }
      expect(r.forced_lists?.length ?? 0).toBe(lists.length);
      forced += lists.length;
    }
    expect(forced).toBeGreaterThan(0);
    const done = got[got.length - 1] as Extract<WaveEvent, { kind: "done" }>;
    expect(done.games).toBe(GAMES);
    expect(done.stages?.policy_ns).toBeGreaterThan(0);
    expect(done.stats?.policy_rows).toBeGreaterThan(0);
    expect(existsSync(join(dir, "inference-env.json"))).toBe(true);
  }, 300_000);

  it("plays no game past the request's max_turns, and a request without the field is the request as before", async () => {
    const turns = async (wave: WaveRequest): Promise<number[]> => (await play(wave)).filter((event): event is Extract<WaveEvent, { kind: "record" }> => event.kind === "record").map((event) => event.record.turns);
    const short = await turns({ ...request, max_turns: 3 });
    expect(short).toHaveLength(GAMES);
    expect(Math.max(...short)).toBeLessThanOrEqual(3);
    expect(Math.max(...(await turns(request)))).toBeGreaterThan(3);
  }, 300_000);

  it("fails closed on a request it cannot serve: a non-zero exit, no record", async () => {
    const bad = { ...request, entries: request.entries.map((entry) => ({ ...entry, teams: { p1: 9, p2: 0 } })) } as WaveRequest;
    const got: WaveEvent[] = [];
    await expect(
      (async () => {
        for await (const event of host().play(bad)) got.push(event);
      })(),
    ).rejects.toThrow(WaveHostError);
    expect(got).toEqual([]);
  }, 60_000);

  it("fails closed when its own arguments name no networks", async () => {
    const got: WaveEvent[] = [];
    await expect(
      (async () => {
        for await (const event of processWaveHost({ command: python as string, args: ["-m", "areneon_ml.native_play.wave_host", "--dex", "x"], env: { ...process.env, PYTHONPATH: modulePath as string }, cwd: root(".") }).play(request)) got.push(event);
      })(),
    ).rejects.toThrow(/exited with code 1/);
    expect(got).toEqual([]);
  }, 60_000);
});
