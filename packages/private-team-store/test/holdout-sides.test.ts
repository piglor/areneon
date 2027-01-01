// Which side new teams take: whole groups of near copies, and no more kept back than the share. Line-ups of letters, and a few of Pokemon.
import { importPaste } from "@areneon/showdown-bridge";
import { lineUp } from "@areneon/team-dataset";
import { describe, expect, it } from "vitest";
import { type KnownTeam, sidesOf } from "../src/holdout-sides.ts";
import { engine, FORMAT_ID } from "./snapshot-support.ts";

const SHARE = 200_000;
const team = (letters: string): ReadonlySet<string> => new Set(letters);
const old = (letters: string, holdout: boolean): KnownTeam => ({ lineUp: team(letters), holdout });
/** `n` teams of their own, no two of them alike. */
const alone = (n: number): ReadonlySet<string>[] => Array.from({ length: n }, (_, i) => new Set(Array.from({ length: 6 }, (_, k) => `${i}-${k}`)));
/** `n` teams that share five. */
const alike = (n: number, name = "x"): ReadonlySet<string>[] => Array.from({ length: n }, (_, i) => new Set([..."ABCDE"].map((one) => name + one).concat(`${name}${i}`)));
/** A draw that gives these numbers in turn. */
const drawing = (...list: number[]): (() => string) => () => String(list.shift()).padStart(4, "0");
const counting = (): (() => string) => {
  let n = 0;
  return () => String(n++).padStart(4, "0");
};
const sides = (known: readonly KnownTeam[], fresh: readonly ReadonlySet<string>[], draw = counting()) => sidesOf({ known, fresh, shared: 5, ppm: SHARE, draw });

describe("sidesOf", () => {
  it("keeps one in five back when no two teams are alike, in the order of the draw", () => {
    expect(sides([], alone(10)).holdout).toEqual([true, true, ...Array<boolean>(8).fill(false)]);
    expect(sides([], alone(5), drawing(3, 2, 0, 1, 4)).holdout).toEqual([false, false, true, false, false]);
    expect(sides([], alone(4)).holdout).toEqual([false, false, false, false]);
  });

  it("puts a group of near copies on one side as a whole, and a chain of them too", () => {
    const pair = alike(2);
    expect(sides([], [...pair, ...alone(8)]).holdout).toEqual([true, true, ...Array<boolean>(8).fill(false)]);
    // ABCDEF and CDEFGH... share only four, but each shares five with the one between.
    const chain = [team("ABCDEF"), team("ACDEFG"), team("CDEFGH")];
    expect(sides([], [...chain, ...alone(12)]).holdout.slice(0, 3)).toEqual([true, true, true]);
    expect(sides([], [...chain, ...alone(12)], drawing(9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12)).holdout.slice(0, 3)).toEqual([false, false, false]);
  });

  it("never keeps a group back that is larger than the share, and goes on to the next", () => {
    const out = sides([], [...alike(6), ...alone(4)]);
    expect(out.holdout).toEqual([...Array<boolean>(6).fill(false), true, true, false, false]);
    expect(out).toMatchObject({ groups: 5, largest: 6, too_large: 1 });
  });

  it("lets a new team follow the held-out team it is alike to, also when the share is full", () => {
    const known = [old("ABCDEF", true), ...alone(4).map((lineUp) => ({ lineUp, holdout: true }))];
    expect(sides(known, [team("ABCDEG"), ...alone(20).slice(10)]).holdout).toEqual([true, ...Array<boolean>(10).fill(false)]);
    // One old team of the group trains already: the held-out one still decides.
    expect(sides([old("ABCDEF", true), old("ABCDEH", false)], [team("ABCDEG"), ...alone(12)]).holdout[0]).toBe(true);
  });

  it("lets new teams train when their group is too large to be kept back, although one of it is held out", () => {
    expect(sides([old("xAxBxCxDxE".replaceAll("x", "") + "z", true)], [...Array.from({ length: 5 }, (_, i) => team(`ABCDE${i}`)), ...alone(4)]).holdout.slice(0, 5)).toEqual(Array<boolean>(5).fill(false));
  });

  it("lets a new team train that is alike to a team which trains already", () => {
    expect(sides([old("ABCDEF", false)], [team("ABCDEG"), ...alone(12)]).holdout.slice(0, 3)).toEqual([false, true, true]);
  });

  it("counts the held-out teams that are there already", () => {
    const known = alone(40).slice(30).map((lineUp, i) => ({ lineUp, holdout: i < 3 }));
    expect(sides(known, alone(10)).holdout.filter(Boolean)).toHaveLength(1);
  });

  it("gives an answer for no new team", () => {
    expect(sides([old("ABCDEF", true)], [])).toEqual({ holdout: [], groups: 1, largest: 1, too_large: 1 });
    expect(sides([], [])).toEqual({ holdout: [], groups: 0, largest: 0, too_large: 0 });
  });

  it.each([["Greninja|Battle Bond", "Greninja|Torrent"], ["Greninja|Protean", "Greninja|Battle Bond"], ["Greninja-Bond|Battle Bond", "Greninja|Torrent"], ["Charizard-Mega-Y|Drought", "Charizard|Blaze"], ["Rotom-Wash|Levitate", "Rotom-Heat|Levitate"]])("keeps %s with %s in one group, whichever is held out", (one, other) => {
    const { mod } = engine.sim.Dex.formats.get(FORMAT_ID);
    const with_ = (first: string, last: string): ReadonlySet<string> => {
      const [name, ability] = first.split("|");
      return lineUp(engine, mod, importPaste(engine, [`${name}\nAbility: ${ability}`, "Incineroar", "Garchomp", "Kingambit", "Sinistcha", last].map((text) => `${text}\n- Protect`).join("\n\n")));
    };
    for (const [there, added] of [[one, other], [other, one]] as const) expect(sides([{ lineUp: with_(there, "Pelipper"), holdout: true }], [...alone(12), with_(added, "Whimsicott")]).holdout.at(-1)).toBe(true);
  });
});
