// Open-sheet games on the native wave path, on the real engine (a run with `sheet_regimes`): one wave request mixes games of the closed format and of
// the open-sheet format (`regime: "open"` on an entry) and the inference service with a Rust worker plays them both.
//  - parity: every open game's two player channels equal, line for line, the channels the pinned Showdown gives when it replays the game's choices in the
//    open format, and the `engine-sheet/1` block built from each seat's own channel at each of its requests is the same either way (both seats);
//  - canary: no `|showteam|` line in the channel of a closed game, and the two sheets (p1, then p2) in every open game's channels;
//  - determinism: the same mixed request played again gives the same record lines, byte for byte, and so do one worker and two, and both regimes played at the
//    same time (ARENEON_NATIVE_REGIMES=together) instead of one after the other.
// Needs what the ring test needs, and the open format's export (`make ninjask` writes it). The `ninjask` CI job sets them and requires them
// (ARENEON_REQUIRE_NINJASK=1); elsewhere the suite is skipped.
import { randomBytes } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, type GamePlan, loadEngine, type PokemonSet, playerChannel, recordBattleTrace, replayActor, sheetFromChannel, sheetRegimeOf } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { WaveEvent, WaveHost } from "../src/native-wave-host.ts";
import { ringWaveHost } from "../src/native-wave-ring.ts";
import { buildWaveRequest, type WaveRequest } from "../src/native-wave-request.ts";

const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const python = process.env.ARENEON_WAVE_HOST_PYTHON;
const modulePath = process.env.ARENEON_LOOP_PY_PATH;
const data = process.env.ARENEON_NINJASK_DATA;
const worker = process.env.ARENEON_WAVE_WORKER;
const CLOSED = ACTIVE_FORMAT;
const OPEN = ACTIVE_OPEN_FORMAT;
const available = python !== undefined && modulePath !== undefined && data !== undefined && worker !== undefined && existsSync(worker) && existsSync(`${data}/format/${OPEN}.json`);
if (!available && process.env.ARENEON_REQUIRE_NINJASK === "1") throw new Error("ARENEON_REQUIRE_NINJASK=1: ARENEON_WAVE_HOST_PYTHON, ARENEON_LOOP_PY_PATH, ARENEON_NINJASK_DATA (with the open format's export) and ARENEON_WAVE_WORKER are needed");

const GAMES = 8;
let dir: string;
let teams: PokemonSet[][];
let plan: GamePlan[];

const env = { ...process.env, PYTHONPATH: [modulePath, process.env.PYTHONPATH].filter((p): p is string => p !== undefined && p !== "").join(delimiter) };
const shared = ["--dex", `${data}/format/${CLOSED}.json`, "--open-dex", `${data}/format/${OPEN}.json`, "--seeded-config", root("fixtures/native-loop/wave-host-tiny.json"), "--rows", "1", "--rinv-checks", "50", "--rinv-views", "4", "--device", "cpu"];
const ring = (workers: number, regimes = "apart"): WaveHost => ringWaveHost({ run_id: () => randomBytes(8).toString("hex"), command: python as string, args: ["-m", "areneon_ml.native_play.service", "--worker-bin", worker as string, "--root", root("."), ...shared], workers, env: { ...env, ARENEON_NATIVE_REGIMES: regimes }, cwd: root(".") });
const requestAt = (path: string): WaveRequest =>
  buildWaveRequest({ engine: loadEngine(), teams, team_hashes: ["a".repeat(64), "b".repeat(64)], plan, ctx: { generation: 1, attempt: 1, ledger_hash: "ledger" }, policy_id: `policy:${"c".repeat(64)}`, threads: 2, sampling: { mode: "argmax", temperature_ppm: 1_000_000, truncation_min_ppm: 0 }, inference_env_path: path, open_format: OPEN });
const play = async (host: WaveHost, wave: WaveRequest): Promise<WaveEvent[]> => {
  const got: WaveEvent[] = [];
  for await (const event of host.play(wave)) got.push(event);
  return got;
};
type Record = Extract<WaveEvent, { kind: "record" }>["record"];
const recordsOf = (got: WaveEvent[]): Record[] => got.flatMap((event) => (event.kind === "record" ? [event.record] : [])).sort((a, b) => a.plan_index - b.plan_index);
const SEATS = ["p1", "p2"] as const;
const isSheet = (line: string): boolean => line.startsWith("|showteam|");

/** The `engine-sheet/1` block of each request a channel holds, from the channel's own lines up to that request. */
function sheetsAt(player: "p1" | "p2", lines: readonly string[], format: string): unknown[] {
  const regime = sheetRegimeOf(loadEngine().commit, format);
  const blocks: unknown[] = [];
  lines.forEach((line, i) => {
    if (!line.startsWith("|request|")) return;
    blocks.push(sheetFromChannel(playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: lines.slice(0, i + 1) }, regime), { team_sheets: regime }));
  });
  return blocks;
}

describe.skipIf(!available)("open-sheet games on the native wave path", () => {
  let first: WaveEvent[];
  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), "wave-open-"));
    const engine = loadEngine();
    teams = ["legal-synthetic.txt", "legal-opponent.txt"].map((file) => engine.sim.Teams.import(readFileSync(root(`fixtures/teams/${CLOSED}/${file}`), "utf8")) as PokemonSet[]);
    // Even games are open, odd ones closed: both regimes in one request, in both seat orders.
    plan = Array.from({ length: GAMES }, (_, game) => ({ game, seed: `sodium,${String(game + 1).padStart(32, "0")}`, teams: { p1: game % 2, p2: (game + 1) % 2 }, opponent: "self", policy_seat: "both", baseline_seed: 0, format_id: game % 2 === 0 ? OPEN : CLOSED }));
    first = await play(ring(1), requestAt(join(dir, "one", "inference-env.json")));
  }, 300_000);
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it("plays every game of both regimes", () => {
    expect(recordsOf(first)).toHaveLength(GAMES);
    expect((first[first.length - 1] as Extract<WaveEvent, { kind: "done" }>).games).toBe(GAMES);
  });

  it("canary: no |showteam| in a closed game's channels, the two sheets in an open game's", () => {
    for (const record of recordsOf(first)) {
      const open = plan[record.plan_index]?.format_id === OPEN;
      for (const seat of SEATS) {
        const sheets = record.channels[seat].filter(isSheet);
        if (!open) expect(sheets, `closed game ${record.plan_index} ${seat}`).toEqual([]);
        else expect(sheets.map((line) => line.split("|")[2]), `open game ${record.plan_index} ${seat}`).toEqual(["p1", "p2"]);
      }
    }
  });

  it("parity: an open game's channels and sheet blocks equal the pinned Showdown's, in both seats", async () => {
    const engine = loadEngine();
    let opened = 0;
    for (const record of recordsOf(first)) {
      const entry = plan[record.plan_index] as GamePlan;
      const format = entry.format_id as string;
      const actors = { p1: replayActor(record.choices as never, "p1"), p2: replayActor(record.choices as never, "p2") };
      const { record: showdown } = await recordBattleTrace(engine, { battle_id: `game-${record.plan_index}`, format_id: format, seed: entry.seed, teams: { p1: teams[entry.teams.p1] as PokemonSet[], p2: teams[entry.teams.p2] as PokemonSet[] }, actors, max_turns: 100, unjudged_runner: true });
      for (const seat of SEATS) {
        expect(record.channels[seat], `game ${record.plan_index} ${seat} channel`).toEqual(showdown.channels[seat]);
        if (format === OPEN) expect(sheetsAt(seat, record.channels[seat], format), `game ${record.plan_index} ${seat} sheet blocks`).toEqual(sheetsAt(seat, showdown.channels[seat], format));
      }
      if (format === OPEN) opened += 1;
    }
    expect(opened).toBe(GAMES / 2);
  }, 300_000);

  it("is byte-identical on rerun, and for another worker count", async () => {
    const lines = (got: WaveEvent[]): string[] => recordsOf(got).map((record) => JSON.stringify(record));
    expect(lines(await play(ring(1), requestAt(join(dir, "again", "inference-env.json"))))).toEqual(lines(first));
    expect(lines(await play(ring(2), requestAt(join(dir, "two", "inference-env.json"))))).toEqual(lines(first));
  }, 300_000);

  it("is byte-identical when both regimes are played at the same time", async () => {
    const lines = (got: WaveEvent[]): string[] => recordsOf(got).map((record) => JSON.stringify(record));
    for (const workers of [1, 2]) expect(lines(await play(ring(workers, "together"), requestAt(join(dir, `together-${workers}`, "inference-env.json"))))).toEqual(lines(first));
  }, 300_000);
});
