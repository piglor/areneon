// THROWAWAY: can the campaign's native server replay a recorded OPEN-sheet battle step by step? Battles are recorded on the pinned
// Showdown in the open format and replayed as the campaign replays them (`compareBattles`, normal seeds and forced draws).
import { join } from "node:path";
import { compareBattles, readBattleTrace, type BattleTrace } from "@areneon/differential/battle";
import { ACTIVE_OPEN_FORMAT, type PokemonSet, randomLegalActor, recordBattleTrace, trainingTeamPool } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { nativeBattleBackend } from "../src/index.ts";
import { COMMIT, engine, FORMAT, HAVE_NATIVE, nativeCommand, PYTHON_MESSAGE, PYTHON_OK, REQUIRED } from "./support.ts";

const BATTLES = 24;
const DATA = process.env.ARENEON_NINJASK_DATA as string;

it("has the built module when it is required", () => {
  if (REQUIRED) expect(PYTHON_OK, PYTHON_MESSAGE).toBe(true);
  if (REQUIRED) expect(HAVE_NATIVE).toBe(true);
});

const record = async (format_id: string, n: number): Promise<BattleTrace> => {
  const pool = trainingTeamPool(engine, ["Illusion"]);
  const team = (k: number): PokemonSet[] => pool.teams[k % pool.teams.length] as PokemonSet[];
  const { trace } = await recordBattleTrace(engine, {
    battle_id: `${format_id}/${n}`,
    format_id,
    seed: `sodium,${(n + 1).toString(16).padStart(32, "0")}`,
    teams: { p1: team(2 * n), p2: team(2 * n + 1) },
    actors: { p1: randomLegalActor(100 + n), p2: randomLegalActor(900 + n) },
    max_turns: 100,
  });
  return readBattleTrace(JSON.parse(JSON.stringify(trace)));
};
const sheets = (trace: BattleTrace, seat: "p1" | "p2"): number => trace.steps.flatMap((s) => s.channels[seat]).filter((line) => line.startsWith("|showteam|")).length;

(HAVE_NATIVE ? describe : describe.skip)("recorded open-sheet battles on the campaign's native server", () => {
  let open: BattleTrace[];
  let closed: BattleTrace[];
  beforeAll(async () => {
    open = [];
    closed = [];
    for (let n = 0; n < BATTLES; n++) open.push(await record(ACTIVE_OPEN_FORMAT, n));
    for (let n = 0; n < 4; n++) closed.push(await record(FORMAT, n));
  }, 900_000);
  const command = (format: string) => ({ ...nativeCommand(), dex: join(DATA, "format", `${format}.json`) });

  it("records open battles that hold both sheets, and closed ones that hold none", () => {
    expect(open.map((t) => [sheets(t, "p1"), sheets(t, "p2")])).toEqual(open.map(() => [2, 2]));
    expect(closed.map((t) => [sheets(t, "p1"), sheets(t, "p2")])).toEqual(closed.map(() => [0, 0]));
  });

  it.each(["natural", "forced"] as const)("replays every step of every open battle with no difference (%s)", (mode) => {
    const backend = nativeBattleBackend(engine, { command: command(ACTIVE_OPEN_FORMAT), backend_commit: COMMIT, mode, judge: "all" });
    try {
      const found = compareBattles(backend, open, 1);
      console.log(JSON.stringify({ mode, battles: open.length, steps: open.reduce((n, t) => n + t.steps.length, 0), differences: found.filter((f) => f.difference !== null).map((f) => f.difference) }));
      expect(found.map((f) => f.difference)).toEqual(open.map(() => null));
    } finally {
      backend.close();
    }
  }, 900_000);

  it("control: the closed format's export does differ on an open battle, so the comparison sees the sheets", () => {
    const backend = nativeBattleBackend(engine, { command: command(FORMAT), backend_commit: COMMIT, judge: "all" });
    try {
      expect(compareBattles(backend, closed, 1).map((f) => f.difference)).toEqual(closed.map(() => null));
      expect(compareBattles(backend, open.slice(0, 1), 1)[0]?.difference).not.toBeNull();
    } finally {
      backend.close();
    }
  }, 900_000);
});
