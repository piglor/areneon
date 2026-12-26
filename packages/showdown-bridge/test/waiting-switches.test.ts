import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { type Actor, type BattleRecord, enumerateCandidates, loadEngine, type Player, type PokemonSet, runBattle, waitingSlots } from "../src/index.ts";

const engine = loadEngine();
const DIR = join(import.meta.dirname, "../../../fixtures/waiting-switch");

interface Turn {
  p1: string;
  p2: string;
  /** The waiting switches of both sides, e.g. `p1:4`, as the engine's queue held them. */
  waiting: string[];
  /** What the pinned engine accepted from p1. */
  accepted: string[];
}
interface Recording {
  format: string;
  seed: string;
  teams: Record<Player, string>;
  choices: { player: Player; choice: string }[];
  at?: number;
  accepted?: string[];
  turns?: Turn[];
}
const recording = (name: string): Recording => JSON.parse(readFileSync(join(DIR, `${name}.json`), "utf8")) as Recording;

class Reached extends Error {}

function play(r: Recording, choices: Recording["choices"], onEnd: (player: Player) => Actor): Promise<BattleRecord> {
  const actor = (player: Player): Actor => {
    const left = choices.filter((c) => c.player === player);
    const last = onEnd(player);
    return (request, context) => left.shift()?.choice ?? last(request, context);
  };
  const teams = { p1: engine.sim.Teams.unpack(r.teams.p1) as PokemonSet[], p2: engine.sim.Teams.unpack(r.teams.p2) as PokemonSet[] };
  return runBattle({ engine, formatId: r.format, seed: r.seed, teams, actors: { p1: actor("p1"), p2: actor("p2") } });
}

/** What the runner gives `seat` at the request after `choices`. */
async function reach(r: Recording, choices: Recording["choices"], seat: Player = "p1"): Promise<{ offered: string[]; pending: number; lines: readonly string[] }> {
  let seen: { offered: string[]; pending: number; lines: readonly string[] } | undefined;
  await play(r, choices, (player) => (request, context) => {
    if (player === seat) {
      const { candidates } = enumerateCandidates(request);
      seen = { offered: candidates.map((c) => c.choice), pending: candidates.filter((c) => c.pending).length, lines: context?.channel ?? [] };
    }
    throw new Reached(player);
  }).catch((error: unknown) => {
    if (!(error instanceof Reached)) throw error;
  });
  if (seen === undefined) throw new Error(`${seat} was not asked`);
  return seen;
}

describe("a forced switch while the partner's switch waits", () => {
  it("does not offer the waiting Pokémon of battle 17975", async () => {
    const r = recording("targeted-17975");
    const { offered, pending } = await reach(r, r.choices.slice(0, r.at));
    expect(offered).toEqual(["pass, switch 3"]);
    expect(pending).toBe(0);
  });

  it("plays battle 17975 on to its end", async () => {
    const r = recording("targeted-17975");
    const record = await play(r, r.choices, (player) => () => {
      throw new Error(`no choice left for ${player}`);
    });
    expect(record.winner).toBe("p2");
    expect(record.choices).toHaveLength(r.choices.length);
  });

  it("covers an Emergency Exit that Trace copied", async () => {
    const r = recording("trace");
    expect((await reach(r, r.choices)).offered).toEqual(r.accepted);
  });

  // Tatsugiri's own switch is cancelled when Dondozo comes in first beside it, so at the later knock-out nothing waits.
  it.each(["p1", "p2"] as const)("offers %s the Pokémon of a switch that Commander cancelled", async (seat) => {
    const { seats, ...rest } = JSON.parse(readFileSync(join(DIR, "commander.json"), "utf8")) as Omit<Recording, "teams" | "choices"> & { seats: Record<Player, Pick<Recording, "teams" | "choices" | "accepted">> };
    const r = { ...rest, ...seats[seat] };
    const { offered, pending, lines } = await reach(r, r.choices, seat);
    expect(lines.some((line) => line.startsWith(`|-activate|${seat}a: Tatsugiri|ability: Commander|`))).toBe(true);
    expect(r.accepted).toEqual(["pass, switch 3", "pass, switch 4"]);
    expect(offered).toEqual(r.accepted);
    expect(pending).toBe(0);
  });

  it("takes only the own Commander of the switching place for a cancelled switch", () => {
    const waiting = (line: string): number[] => waitingSlots("p1", ["|turn|3", line], "switch 4, switch 3");
    expect(waiting("|-activate|p1a: Tatsugiri|ability: Commander|[of] p1b: Dondozo")).toEqual([3]);
    expect(waiting("|-activate|p1b: Tatsugiri|ability: Commander|[of] p1a: Dondozo")).toEqual([4]);
    expect(waiting("|-activate|p2a: Tatsugiri|ability: Commander|[of] p2b: Dondozo")).toEqual([4, 3]);
    expect(waiting("|-activate|p1a: Tatsugiri|ability: Forewarn|[of] p2b: Dondozo")).toEqual([4, 3]);
    // One of an earlier turn says nothing about this turn's switch.
    expect(waitingSlots("p1", ["|-activate|p1a: Tatsugiri|ability: Commander|[of] p1b: Dondozo", "|turn|3"], "switch 4, switch 3")).toEqual([4, 3]);
  });

  it("offers what the engine accepts whichever side has a switch waiting, and shows nothing of the other side's", async () => {
    const r = recording("both-sides");
    const given = new Map<string, Set<string>>();
    const sides = new Set<string>();
    for (const turn of r.turns as Turn[]) {
      const { offered, lines } = await reach(r, [...r.choices, { player: "p1", choice: turn.p1 }, { player: "p2", choice: turn.p2 }]);
      expect(offered).toEqual(turn.accepted);
      given.set(turn.p1, (given.get(turn.p1) ?? new Set()).add(JSON.stringify([offered, lines])));
      sides.add([...new Set(turn.waiting.map((w) => w.slice(0, 2)))].sort().join());
    }
    expect([...sides].sort()).toEqual(["", "p1", "p1,p2", "p2"]);
    // One own choice gives one list and one channel, whatever the other side has waiting.
    expect([...given.values()].every((views) => views.size === 1)).toBe(true);
  });
});
