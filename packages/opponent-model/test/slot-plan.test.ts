// The belief with fractions that need not be in lowest terms has the values of the one in lowest terms, and the block reads nothing else:
// its rounding is a function of the value, exact ties included.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import { describe, expect, it, vi } from "vitest";
import { belief, beliefValues, moveInclusions, opponentSheet, roundPpm } from "../src/index.ts";
import { type Ratio, gcd, ratio } from "../src/ratio.ts";
import { loadEngine } from "../../showdown-bridge/src/index.ts";
import { ROOT, realVocabulary } from "./real.ts";
import { config, hidingConfig, input, prior } from "./support.ts";

const HASH = "a".repeat(64);
const SWITCH = (letter: "a" | "b", name: string, species: string): string => `|switch|p2${letter}: ${name}|${species}, L50, M|100/100`;
/** The rational values of everything in a belief: each fraction in lowest terms. */
const values = (value: unknown): string =>
  JSON.stringify(value, (_, v: unknown) => {
    if (typeof v === "bigint") return `${v}n`;
    if (typeof v !== "object" || v === null || !("num" in v)) return v;
    const { num, den } = ratio((v as Ratio).num, (v as Ratio).den);
    return `${num}/${den}`;
  });
const fractions = (value: unknown): Ratio[] => {
  if (typeof value !== "object" || value === null) return [];
  return "num" in value ? [value as Ratio] : Object.values(value).flatMap(fractions);
};
const lowest = (r: Ratio): boolean => gcd(r.num, r.den) === 1n || (r.num === 0n && r.den === 1n);

describe("rounding a fraction that is not in lowest terms", () => {
  const factors = [1n, 2n, 3n, 64n, 10n ** 40n + 7n];

  it("rounds an exact half up, whatever the common factor, and a value just beside it to its own side", () => {
    // (2 n + 1) / 2000000 is exactly n + 1/2 ppm.
    for (const n of [0n, 1n, 7812n, 333333n, 999999n]) {
      for (const k of factors) {
        const near = 10n ** 30n;
        expect(roundPpm({ num: (2n * n + 1n) * k, den: 2_000_000n * k })).toBe(Number(n + 1n));
        expect(roundPpm({ num: ((2n * n + 1n) * near - 1n) * k, den: 2_000_000n * near * k })).toBe(Number(n));
        expect(roundPpm({ num: ((2n * n + 1n) * near + 1n) * k, den: 2_000_000n * near * k })).toBe(Number(n + 1n));
      }
    }
  });

  it("gives every fraction of a grid the ppm of its lowest terms", () => {
    for (let den = 1n; den <= 64n; den += 1n) for (let num = 0n; num <= den; num += 1n) for (const k of factors) expect(roundPpm({ num: num * k, den: den * k })).toBe(roundPpm(ratio(num, den)));
  });
});

describe("the belief with unreduced fractions", () => {
  /** An item of gamma and an ability of beta (two formes) with probability exactly 1/128, that is 7812.5 ppm. */
  const tied = (p: UsagePrior): void => {
    const forme = (species: number, at: number) => (p.species[species] as UsagePrior["species"][number]).formes[at] as UsagePrior["species"][number]["formes"][number];
    forme(0, 0).items = { denominator: 1, entries: [], no_item: 1, residual: 0, unmapped: 0 };
    forme(4, 0).items = { denominator: 128, entries: [{ id: "ix", weight: 1 }, { id: "iy", weight: 126 }], no_item: 1, residual: 0, unmapped: 0 };
    forme(1, 0).abilities = { denominator: 128, entries: [{ id: "b1", weight: 127 }, { id: "b2", weight: 1 }], residual: 0, unmapped: 0 };
  };
  const cases = {
    preview: input(),
    "a tie": input([], { prior: prior(tied) }),
    revealed: input([SWITCH("a", "Gam", "Gamma"), SWITCH("b", "Alp", "Alpha"), "|-item|p2a: Gam|Ix", "|-ability|p2b: Alp|A2", "|move|p2b: Alp|Mb"]),
    "a Mega Evolution": input([SWITCH("a", "Bet", "Beta"), "|detailschange|p2a: Bet|Beta-Mega, L50, M", "|-mega|p2a: Bet|Beta|Betite"]),
    "an unsettled disguise": input([SWITCH("a", "Alp", "Alpha")], { config: hidingConfig }),
  };

  it.each(Object.entries(cases))("%s: the same values, block and move inclusions", (_, i) => {
    const [reduced, plain] = [belief(i), beliefValues(i)];
    expect(values(plain)).toBe(values(reduced));
    expect(fractions(reduced).every(lowest)).toBe(true);
    expect(opponentSheet(plain, i.opponent, HASH)).toEqual(opponentSheet(reduced, i.opponent, HASH));
    expect(moveInclusions(plain, i.opponent)).toEqual(moveInclusions(reduced, i.opponent));
  });

  it("a tie is one, is not in lowest terms on the way, and rounds up in both", () => {
    const i = cases["a tie"];
    const [reduced, plain] = [belief(i), beliefValues(i)];
    const tie = (b: typeof reduced): Ratio[] => [b.slots[2]?.items.find((m) => m.id === "ix")?.p, b.slots[1]?.abilities.find((m) => m.id === "b2")?.p] as Ratio[];
    expect(tie(reduced)).toEqual([ratio(1n, 128n), ratio(1n, 128n)]);
    expect(tie(plain).map(lowest)).toEqual([false, false]);
    for (const b of [reduced, plain]) {
      const block = opponentSheet(b, i.opponent, HASH);
      expect(block.slots[2]?.item.entries.find((e) => e.id === "ix")?.ppm).toBe(7813);
      expect(block.slots[1]?.ability.entries.find((e) => e.id === "b2")?.ppm).toBe(7813);
    }
  });
});

describe("an unsettled disguise", () => {
  it("is refused without its mixed marginals being made, and they are the belief's when read", () => {
    const i = input([SWITCH("a", "Alp", "Alpha")], { config: hidingConfig });
    const plain = beliefValues(i);
    const slots = vi.spyOn(plain, "slots", "get");
    expect(opponentSheet(plain, i.opponent, HASH).source.refusal).toBe("disguise_unsettled");
    expect(moveInclusions(plain, i.opponent)).toEqual({ refused: "disguise_unsettled" });
    expect(slots).not.toHaveBeenCalled();
    expect(plain.slots).toBe(plain.slots);
    expect(plain.slots).toHaveLength(6);
  });
});

describe("two formes that are exactly equally likely", () => {
  it("the likeliest forme of the marginal is the first by id, that of the assignment the first of the prior", () => {
    // Greninja at Team Preview, whose hidden forme comes from another prior entry, among five that show their Mega stones.
    const equal = JSON.parse(readFileSync(join(ROOT, "config/opponent-model", realVocabulary.format_id, `role-sets.fill-uniform-v1.${loadEngine().commit.slice(0, 8)}.json`), "utf8")) as UsagePrior;
    const stoneOf = new Map(realVocabulary.roster.flatMap((r) => (r.required_item === undefined ? [] : [[r.id, r.required_item] as const])));
    const holders = equal.species.flatMap((s) => s.formes.filter((f) => s.id !== "greninja" && f.id !== s.id && stoneOf.has(f.id)).slice(0, 1).map((f) => ({ id: s.id, stone: stoneOf.get(f.id) as string }))).slice(0, 5);
    const { opponent } = input();
    const [blank] = opponent.roster;
    const roster = [{ id: "greninja", stone: null }, ...holders].map(({ id, stone }) => ({ ...(blank as NonNullable<typeof blank>), base_species: id, species: id, item: stone, item_known: stone !== null }));
    const found = belief({ prior: equal, vocabulary: realVocabulary, config, opponent: { ...opponent, roster }, flags: [] });
    const half = ratio(1n, 2n);
    expect(found.slots[0]?.formes).toEqual([{ id: "greninjabond", mega: false, p: half }, { id: "greninjamega", mega: true, p: half }]);
    expect(found.slots[0]?.mode.forme).toBe("greninjabond");
    expect(found.assignments[0]?.slots[0]?.formes.map((f) => f.id)).toEqual(["greninjamega", "greninjabond"]);
    expect(found.assignments[0]?.slots[0]?.mode.forme).toBe("greninjamega");
  });
});
