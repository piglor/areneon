// The N6 cases of ADR-025 (review finding, slice 2 part 4): Trick and Switcheroo, Knock Off, berry consumption and Mega
// Evolution, as hand-written channels on the hand-made vocabulary. In each the TRUE set (written in the test, never given
// to the belief) stays possible at every step, and an item received from another Pokemon adds item evidence only where the
// reader records the transfer: a received item is flagged by the reader and the belief reads no item from it.

import { describe, expect, it } from "vitest";
import { belief } from "../src/index.ts";
import type { OpponentBelief } from "../src/index.ts";
import { input, text } from "./support.ts";

const SWITCH = "|switch|p2a: Alp|Alpha, L50, M|100/100";
const items = (b: OpponentBelief, species = "alpha") => b.slots.find((s) => s.species === species)!.items;
const possible = (b: OpponentBelief, species: string, item: string | null) => items(b, species).some((m) => m.id === item && m.p.num > 0n);
const at = (lines: readonly string[]) => belief(input([SWITCH, ...lines]));
const bare = belief(input([SWITCH]));

describe("Trick and Switcheroo (item swaps)", () => {
  // The true alpha holds ix. Trick gives it iy, the item of the Pokemon it swapped with.
  const TRICK = "|-item|p2a: Alp|Iy|[from] move: Trick";
  const SWITCHEROO = "|-item|p2a: Alp|Iy|[from] move: Switcheroo";

  it("the received item is no evidence about alpha's own: the belief is the one without the line, and the true item stays possible", () => {
    for (const line of [TRICK, SWITCHEROO]) {
      const b = at([line]);
      expect(possible(b, "alpha", "ix")).toBe(true);
      expect(text(b.slots)).toBe(text(bare.slots));
    }
  });

  it("a later reveal on the same Pokemon is still the received item's: the taint is sticky, so nothing is concluded", () => {
    const b = at([TRICK, "|-damage|p2a: Alp|90/100|[from] item: Iy"]);
    expect(possible(b, "alpha", "ix")).toBe(true);
  });

  it("an item shown before the swap is evidence and stays the Pokemon's own while no swap is recorded", () => {
    const b = at(["|-damage|p2a: Alp|90/100|[from] item: Ix"]);
    expect(items(b)).toEqual([{ id: "ix", p: { num: 1n, den: 1n } }]);
  });
});

describe("Knock Off and berry consumption (item loss)", () => {
  it("a knocked-off item was the set's: it is the one item possible, though the Pokemon holds none now", () => {
    const b = at(["|-enditem|p2a: Alp|Ix|[from] move: Knock Off|[of] p1a: Foe"]);
    expect(items(b)).toEqual([{ id: "ix", p: { num: 1n, den: 1n } }]);
  });

  it("a berry eaten was the set's, whether its effect is shown before or after it ends", () => {
    const [heal, end] = ["|-heal|p2a: Alp|100/100|[from] item: Iy", "|-enditem|p2a: Alp|Iy|[eat]"];
    for (const lines of [[heal, end], [end, heal], [end]]) expect(items(at(lines))).toEqual([{ id: "iy", p: { num: 1n, den: 1n } }]);
  });

  it("an item that was handed over and then lost stays no evidence", () => {
    const b = at(["|-item|p2a: Alp|Iy|[from] move: Trick", "|-enditem|p2a: Alp|Iy|[from] move: Knock Off|[of] p1a: Foe"]);
    expect(possible(b, "alpha", "ix")).toBe(true);
  });

  it("no two Pokemon of a team hold the same item, so gamma cannot hold the one alpha lost", () => {
    const b = at(["|-enditem|p2a: Alp|Ix|[from] move: Knock Off|[of] p1a: Foe"]);
    expect(items(bare, "gamma").some((one) => one.id === "ix")).toBe(true);
    expect(items(b, "gamma")).toEqual(items(bare, "gamma").filter((one) => one.id !== "ix").map((one) => ({ id: one.id, p: expect.anything() as never })));
  });
});

describe("Mega Evolution (B1) keeps the true set possible at each stage", () => {
  const BET = "|switch|p2a: Bet|Beta, L50, M|100/100";
  const stages = [
    ["Team Preview", []],
    ["after the switch-in", [BET]],
    ["after the Evolution", [BET, "|detailschange|p2a: Bet|Beta-Mega, L50, M", "|-mega|p2a: Bet|Beta|Betite"]],
  ] as const;

  it.each(stages)("%s: the true holder of the stone (as the Mega forme) and its ability have a probability above zero", (_name, lines) => {
    const b = belief(input(lines));
    const beta = b.slots.find((s) => s.species === "beta")!;
    expect(beta.formes.some((f) => f.id === "betamega" && f.p.num > 0n)).toBe(true);
    expect(beta.items.some((m) => m.id === "betite" && m.p.num > 0n)).toBe(true);
    // before the Evolution the ability is the base species'; after it, the Mega forme's
    const abilities = beta.abilities.map((m) => m.id);
    expect(abilities.some((a) => a === (lines.length === 3 ? "bmega" : "b1"))).toBe(true);
  });
});
