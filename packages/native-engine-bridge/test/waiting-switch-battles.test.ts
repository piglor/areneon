import type { BattleBackend } from "@areneon/differential/battle";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { nativeBattleBackend } from "../src/index.ts";
import { COMMIT, engine, FORMAT, HAVE_NATIVE, nativeCommand } from "./support.ts";
import { type AimedBattle, aimedBattle, listsOf } from "./waiting-switch-battles.ts";

// The list of every aimed forced switch against what the pinned engine takes, for the Showdown side and for the native engine.
// `ARENEON_WAITING_BATTLES` sets the number of battles and `ARENEON_WAITING_FROM` the first; `ARENEON_WAITING_CASES` asks for at least
// that many cases in which an own switch waits, with both seats and every holder. `ARENEON_WAITING_CONTROL` names the tree of an older
// engine (with `python` and `data`), whose lists offer the waiting Pokemon.
const count = (name: string, fallback: number): number => {
  const value = Number(process.env[name] ?? fallback);
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`${name} is not a count`);
  return value;
};
const BATTLES = count("ARENEON_WAITING_BATTLES", 60);
const FROM = count("ARENEON_WAITING_FROM", 0);
const CASES = count("ARENEON_WAITING_CASES", 1);
const CONTROL = process.env.ARENEON_WAITING_CONTROL;

/** Enough battles for both kinds on both seats: the rarest, a cancelled switch of p2, comes first in battle 71 and three times in these. */
const SMALL = 160;

type Tally = Record<string, number>;
const add = (tally: Tally, key: string): void => {
  tally[key] = (tally[key] ?? 0) + 1;
};
const sum = (tally: Tally, part: string): number => Object.entries(tally).reduce((n, [key, value]) => (key.split(" ").includes(part) ? n + value : n), 0);

/** Plays the battles one by one and hands each to `see`, so that only one is held. */
async function each(battles: number, see: (battle: AimedBattle, n: number) => void): Promise<void> {
  for (let n = FROM; n < FROM + battles; n += 1) see(await aimedBattle(engine, FORMAT, n), n);
}

/** The Showdown side's own list at a case: the mask the battle's trace holds. */
const recorded = (battle: AimedBattle, k: number): string[] => {
  const c = battle.cases[k] as AimedBattle["cases"][number];
  return (battle.trace.steps[c.step]?.requests[c.seat].at(-1)?.mask ?? []).map((m) => m.choice);
};

/** The recorded battle played back with every list changed by `edit`: a backend whose only fault is its lists. */
function replayed(battle: AimedBattle, edit: (choices: string[], step: number, seat: "p1" | "p2") => string[]): BattleBackend {
  let at = 0;
  const output = (): never => {
    const step = battle.trace.steps[at] as AimedBattle["trace"]["steps"][number];
    const ends = at === battle.trace.steps.length - 1;
    const requests = Object.fromEntries((["p1", "p2"] as const).map((seat) => [seat, step.requests[seat].map((r) => (r.mask === undefined ? r : { ...r, mask: edit(r.mask.map((m) => m.choice), at, seat).map((choice) => r.mask?.find((m) => m.choice === choice) ?? { choice, verdict: "legal" }) }))]));
    at += 1;
    return { channels: step.channels, requests, draws: step.draws, ended: ends, winner: ends ? battle.trace.outcome.winner : null, turns: battle.trace.outcome.turns } as never;
  };
  return {
    start: (batch: unknown[]) => batch.map(() => ({ ok: true, result: { handle: "h", output: output() } })),
    step: (batch: unknown[]) => batch.map(() => ({ ok: true, result: output() })),
    release: () => undefined,
  } as unknown as BattleBackend;
}

const native = (command: ReturnType<typeof nativeCommand>): ReturnType<typeof nativeBattleBackend> =>
  // The lists are compared with the pinned engine, so the native engine's own verdicts on them are not asked for.
  nativeBattleBackend(engine, { command, backend_commit: COMMIT, mode: "natural", judge: "pending" });

describe("forced switches after an own switch of the same turn", () => {
  it("offers on the Showdown side what the pinned engine takes, and tells each case from the list it would have without the rule", { timeout: 120_000 }, async () => {
    const seen: Tally = {};
    await each(SMALL, (battle, n) => {
      for (const [k, c] of battle.cases.entries()) {
        expect(recorded(battle, k), `battle ${n}, step ${c.step}, ${c.seat}`).toEqual(c.accepted);
        add(seen, `${c.kind} ${c.seat}`);
        if (c.kind === "plain") continue;
        expect(c.wrong).not.toEqual(c.accepted);
        // Only Commander cancels a waiting switch: another way would need its own line in the rule.
        if (c.kind === "cancelled") expect(c.commander, `battle ${n}, step ${c.step}: a cancelled switch without Commander`).toBe(true);
      }
    });
    for (const seat of ["p1", "p2"]) for (const kind of ["waits", "cancelled"]) expect(seen[`${kind} ${seat}`] ?? 0, `${kind} ${seat}`).toBeGreaterThan(0);
  });

  it("finds a backend whose lists ignore the waiting or the cancelled switch", { timeout: 120_000 }, async () => {
    const seen: Tally = {};
    await each(SMALL, (battle) => {
      const broken = replayed(battle, (choices, step, seat) => battle.cases.find((c) => c.kind !== "plain" && c.step === step && c.seat === seat)?.wrong ?? choices);
      const first = battle.cases.findIndex((c) => c.kind !== "plain");
      const { equal, verdicts } = listsOf(broken, battle);
      expect(equal).toBe(first < 0);
      if (first >= 0) add(seen, verdicts[first] as string);
      expect(listsOf(replayed(battle, (choices) => choices), battle).verdicts.every((v) => v === "equal")).toBe(true);
    });
    expect(Object.keys(seen)).toEqual(["waiting_slot"]);
  });

  it.skipIf(!HAVE_NATIVE)("offers in the native engine what the pinned engine takes", { timeout: 6_000_000 }, async () => {
    const seen: Tally = {};
    const events: Tally = {};
    const quiet: Tally = { knocked_out: 0, eject_button: 0, red_card: 0 };
    const differing: string[] = [];
    const backend = native(nativeCommand());
    try {
      await each(BATTLES, (battle, n) => {
        const { equal, verdicts } = listsOf(backend, battle);
        if (!equal) differing.push(`battle ${n}`);
        for (const [k, c] of battle.cases.entries()) {
          if (verdicts[k] !== "equal") differing.push(`battle ${n}, step ${c.step}, ${c.seat}, ${c.kind}: ${verdicts[k] as string}`);
          add(seen, `${c.kind} ${c.seat} ${c.holder} ${c.both ? "both" : "one"}`);
          for (const event of c.events) add(events, `${c.kind} ${event}`);
        }
        for (const [name, value] of Object.entries(battle.quiet)) quiet[name] = (quiet[name] ?? 0) + value;
      });
    } finally {
      backend.close();
    }
    process.stdout.write(`${JSON.stringify({ from: FROM, battles: BATTLES, waits: sum(seen, "waits"), cancelled: sum(seen, "cancelled"), seen, events, quiet, differing: differing.length })}\n`);
    expect(differing).toEqual([]);
    expect(sum(seen, "waits")).toBeGreaterThanOrEqual(CASES);
    if (CASES < 1000) return;
    const waits = Object.fromEntries(Object.entries(seen).filter(([key]) => key.startsWith("waits ")));
    for (const part of ["p1", "p2", "own", "trace", "imposter", "both"]) expect(sum(waits, part), part).toBeGreaterThan(0);
  });

  it.skipIf(!HAVE_NATIVE || CONTROL === undefined)("fails on the older engine, whose lists offer the waiting Pokemon", { timeout: 6_000_000 }, async () => {
    const seen: Tally = {};
    const command = nativeCommand();
    const old = CONTROL as string;
    const backend = native({ ...command, dex: join(old, "data/format", `${FORMAT}.json`), env: { PYTHONPATH: join(old, "python") } });
    try {
      await each(BATTLES, (battle) => {
        const { verdicts } = listsOf(backend, battle);
        for (const [k, c] of battle.cases.entries()) add(seen, `${c.kind} ${verdicts[k] as string}`);
      });
    } finally {
      backend.close();
    }
    process.stdout.write(`${JSON.stringify({ control: true, from: FROM, battles: BATTLES, seen })}\n`);
    expect(seen["waits waiting_slot"] ?? 0).toBeGreaterThan(0);
    // Not one case in which that engine had the right list: the comparison sees the fault wherever it reaches it.
    expect(seen["waits equal"] ?? 0).toBe(0);
  });
});
