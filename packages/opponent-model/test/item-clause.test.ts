import { describe, expect, it } from "vitest";
import { MAX_CLAUSE_SLOTS, clauseTables, solveItemClause } from "../src/item-clause.ts";

describe("the Item Clause subset DP", () => {
  // Two slots, two items. Slot 0: x 1, y 2, none 3. Slot 1: x 4, y 5, none 6.
  const w = { items: [[1n, 2n], [4n, 5n]], none: [3n, 6n] };

  it("the normaliser and marginals of the worked case", () => {
    const r = solveItemClause(w, true);
    // 6 * 15 = 90 assignments by weight, minus (x,x) = 1*4 and (y,y) = 2*5; "no item" twice is allowed.
    expect(r.normaliser).toBe(76n);
    expect(r.items).toEqual([[11n, 20n], [20n, 20n]]);
    expect(r.none).toEqual([45n, 36n]);
  });

  it("without the clause the slots are independent", () => {
    const r = solveItemClause(w, false);
    expect(r.normaliser).toBe(90n);
    expect(r.items).toEqual([[15n, 30n], [24n, 30n]]);
    expect(r.none).toEqual([45n, 36n]);
  });

  it("matches brute force on seeded weights with four slots", () => {
    let seed = 12345;
    const next = (): bigint => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      return BigInt(seed % 7);
    };
    const slots = 4;
    const m = 5;
    const items = Array.from({ length: slots }, () => Array.from({ length: m }, next));
    const none = Array.from({ length: slots }, () => next() + 1n);
    const got = solveItemClause({ items, none }, true);
    // Brute force over every assignment: -1 is "no item".
    let total = 0n;
    const marg = items.map((row) => row.map(() => 0n));
    const noneMarg = none.map(() => 0n);
    const pick: number[] = [];
    const walk = (i: number): void => {
      if (i === slots) {
        const used = pick.filter((x) => x >= 0);
        if (new Set(used).size !== used.length) return;
        let weight = 1n;
        pick.forEach((x, s) => (weight *= x < 0 ? (none[s] as bigint) : ((items[s] as bigint[])[x] as bigint)));
        total += weight;
        pick.forEach((x, s) => {
          if (x < 0) noneMarg[s] = (noneMarg[s] as bigint) + weight;
          else ((marg[s] as bigint[])[x] as bigint) += weight;
        });
        return;
      }
      for (let x = -1; x < m; x += 1) {
        pick[i] = x;
        walk(i + 1);
      }
    };
    walk(0);
    expect(got.normaliser).toBe(total);
    expect(got.items).toEqual(marg);
    expect(got.none).toEqual(noneMarg);
  });

  it.each([[2, "few weights, so many equal items and zeros"], [3, "few weights"], [2 ** 30, "every item its own weights"]])("gives the sums of the tables over the items one by one (weights below %i: %s)", (span) => {
    let state = 7n;
    const below = (n: number): number => {
      state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
      return Number(state >> 33n) % n;
    };
    for (let round = 0; round < 20; round += 1) {
      const slots = 1 + below(7);
      const m = below(25);
      const draw = (n: number): bigint[] => Array.from({ length: n }, () => BigInt(below(span)) * BigInt(below(span)));
      const w = { items: Array.from({ length: slots }, () => draw(m)), none: draw(slots) };
      const { forward, backward } = clauseTables(w);
      const full = (1 << slots) - 1;
      const got = solveItemClause(w, true);
      expect(got.normaliser).toBe(backward[0]?.[full]);
      w.items.forEach((row, i) => {
        const joints = row.map((x, k) => {
          let total = 0n;
          for (let mask = 0; mask <= full; mask += 1) if ((mask & (1 << i)) === 0) total += (forward[k]?.[mask] as bigint) * x * (backward[k + 1]?.[full & ~mask & ~(1 << i)] as bigint);
          return total;
        });
        expect(got.items[i]).toEqual(joints);
        expect(got.none[i]).toBe(joints.reduce((rest, x) => rest - x, got.normaliser));
      });
    }
  });

  it("a slot that must hold the same item as another has no allowed world", () => {
    const r = solveItemClause({ items: [[1n], [1n]], none: [0n, 0n] }, true);
    expect(r.normaliser).toBe(0n);
  });

  it("handles no items at all and refuses more slots than it is built for", () => {
    expect(solveItemClause({ items: [[], []], none: [2n, 3n] }, true)).toEqual({ normaliser: 6n, items: [[], []], none: [6n, 6n] });
    const many = MAX_CLAUSE_SLOTS + 1;
    expect(() => solveItemClause({ items: Array.from({ length: many }, () => []), none: Array.from({ length: many }, () => 1n) }, true)).toThrow(RangeError);
  });

  it("works above 2^64 and stays exact", () => {
    const big = 10n ** 30n;
    const r = solveItemClause({ items: [[big], [big]], none: [big, big] }, true);
    expect(r.normaliser).toBe(3n * big * big); // (big+big)(big+big) - big*big
    expect(r.items[0]).toEqual([2n * big * big - big * big]);
  });
});
