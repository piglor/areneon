// What a solver keeps between requests never changes a belief: whatever it was asked before, and however little it may keep.
import type { PublicMon, PublicSheetMon, PublicSide } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { BeliefError, type BeliefRequest, belief, createBeliefSolver } from "../src/index.ts";
import { Recent } from "../src/recent.ts";
import { hidingConfig, input, text } from "./support.ts";

describe("the most recently used results", () => {
  it("drops the one unused for longest, and makes it again when asked", () => {
    const made: string[] = [];
    const recent = new Recent<string>(2);
    const ask = (key: string): string => recent.of(key, () => (made.push(key), key.toUpperCase()));
    expect(["a", "b", "a", "c", "a", "b"].map(ask)).toEqual(["A", "B", "A", "C", "A", "B"]);
    expect(made).toEqual(["a", "b", "c", "b"]);
    expect(recent.counts()).toEqual({ asked: 6, made: 4, held: 2 });
  });
});

describe("one solver over requests that differ in one thing", () => {
  const { prior, vocabulary, opponent } = input();
  const records = { prior, vocabulary, config: hidingConfig };
  const sheet = (at: number, change: Partial<PublicSheetMon> = {}): PublicSheetMon[] =>
    vocabulary.roster.filter((r) => r.required_item === undefined).map((r) => ({ species: r.id, item: null, ability: r.abilities[0], moves: [...r.moves], nature: null, gender: null, level: 50 })).map((s, i) => (i === at ? { ...s, ...change } : s));
  const side = (change: Partial<PublicMon>, at = 0, sheets?: PublicSheetMon[]): BeliefRequest => {
    const roster = opponent.roster.map((mon, i) => (i === at ? { ...mon, ...change } : mon));
    return { opponent: { ...opponent, roster, ...(sheets === undefined ? {} : { sheet: sheets }) } as PublicSide, flags: [] };
  };
  const trapped = (ability: string): BeliefRequest => ({ ...side({ active_slot: "a", brought: true }), trapping: { observed: [0], shows: (c) => [c.ability === ability ? 1 : 0] } });
  const evolved = { species: "betamega", mega: true, mega_stone: "betite", brought: true };
  const requests: Record<string, BeliefRequest> = {
    preview: side({}),
    settled: side({ brought: true }),
    name: side({ name: "Al" }),
    level: side({ level: 49 }),
    gender: side({ gender: "F" }),
    item: side({ item: "ix", item_known: true }),
    "another item": side({ item: "iy", item_known: true }),
    ability: side({ ability: "a2" }),
    move: side({ moves_revealed: ["mb"] }),
    moves: side({ moves_revealed: ["mb", "mc"] }),
    "the moves in the other order": side({ moves_revealed: ["mc", "mb"] }),
    "moves of a copy": side({ moves_revealed: ["mb"], volatiles: ["transform"] }),
    "another species": side({ species: "beta" }, 1),
    evolved: side(evolved, 1),
    "evolved, stone unknown": side({ ...evolved, mega_stone: null }, 1),
    "evolved by another stone": side({ ...evolved, mega_stone: "ix" }, 1),
    "an ability excluded": trapped("a1"),
    "the other excluded": trapped("a2"),
    "a disguise possible": side({ brought: true, moves_revealed: ["em1"] }),
    "the same with none": { ...side({ brought: true, moves_revealed: ["em1"] }), opponent: { ...opponent, roster: opponent.roster.map((mon, i) => (i === 0 ? { ...mon, brought: true, moves_revealed: ["em1"] } : i === 4 ? { ...mon, brought: true } : mon)) } as PublicSide },
    sheet: side({}, 0, sheet(0)),
    "sheet item": side({}, 0, sheet(0, { item: "ix" })),
    "sheet ability": side({}, 0, sheet(0, { ability: "a2" })),
    "sheet moves": side({}, 0, sheet(0, { moves: ["ma", "mb"] })),
    "sheet nature": side({}, 0, sheet(0, { nature: "hardy" })),
    "sheet gender": side({ gender: "M" }, 0, sheet(0, { gender: "F" })),
    "sheet level": side({}, 0, sheet(0, { level: 49 })),
  };
  const outcome = (run: () => unknown): string => {
    try {
      return text(run());
    } catch (e) {
      if (!(e instanceof BeliefError)) throw e;
      return JSON.stringify([e.code, e.message, e.slot, e.detail]);
    }
  };
  const list = Object.entries(requests);
  const alone = new Map(list.map(([name, request]) => [name, outcome(() => belief({ ...records, ...request }))]));

  it("the requests are different ones: most give a belief, some a refusal", () => {
    expect(new Set(alone.values()).size).toBeGreaterThan(20);
    expect([...alone.values()].filter((o) => o.startsWith("["))).not.toHaveLength(0);
  });

  it.each([1, 7, 1024])("every pair in both orders gives what each gives alone (at most %i kept)", (limit) => {
    for (const [first] of list) {
      const solver = createBeliefSolver(records, limit);
      const ask = (name: string): string => outcome(() => solver.belief(requests[name] as BeliefRequest));
      for (const [second] of list) for (const name of [first, second]) expect(ask(name), `${first}, ${second}`).toBe(alone.get(name));
      const { asked, made, held } = solver.memo();
      expect(held).toBeLessThanOrEqual(limit);
      expect(made).toBeLessThanOrEqual(asked);
    }
  });
});
