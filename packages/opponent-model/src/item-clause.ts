// The Item Clause joint (ADR-025 section 3, review finding N2): the slots couple only through the
// rule that no two of them hold the same item, and "no item" is exempt (several slots may hold
// none). With integer weights a[i][x] for slot i holding item x (everything else about the slot
// already summed in), the joint weight of an assignment is the product of the a[i][x_i] over
// assignments in which no item appears twice. `solveColumns` sums the joint exactly by inclusion
// and exclusion over the ways to group the slots, with the items that every slot weighs alike as
// one column. `clauseTables` is the exact DP over the items one by one, with the subset of slots
// that already hold an item as its state (2^N subsets, 64 for six slots): the sampler draws from
// it, and the tests hold the sums to it.

export interface ClauseWeights {
  /** weights[i][j]: the weight of slot i holding item j (items in a fixed order, the same for every slot). */
  readonly items: readonly (readonly bigint[])[];
  /** none[i]: the weight of slot i holding no item. */
  readonly none: readonly bigint[];
}

export interface ClauseResult {
  /** The sum of the joint weights of all allowed assignments. */
  readonly normaliser: bigint;
  /** items[i][j]: the joint weight of the assignments in which slot i holds item j; divide by the normaliser. */
  readonly items: readonly (readonly bigint[])[];
  /** none[i]: the same for slot i holding no item. */
  readonly none: readonly bigint[];
}

/** Items that every slot gives the same weights as one another: the weight each slot gives one of them, and how many they are. */
export interface ItemColumn {
  readonly weights: readonly bigint[];
  readonly count: number;
}

export interface ColumnResult {
  /** The sum of the joint weights of all allowed assignments. */
  readonly normaliser: bigint;
  /** items[i][g]: the weight the other slots leave when slot i holds one item of column g; times the slot's own weight it is that item's joint. */
  readonly items: readonly (readonly bigint[])[];
  /** none[i]: the same when slot i holds no item. */
  readonly none: readonly bigint[];
}

const product = (values: readonly bigint[]): bigint => values.reduce((p, x) => p * x, 1n);

/** Without the clause the slots are independent: the other slots leave the product of their totals. */
function independent(columns: readonly ItemColumn[], none: readonly bigint[]): ColumnResult {
  const totals = none.map((n, i) => columns.reduce((s, c) => s + BigInt(c.count) * (c.weights[i] as bigint), n));
  const rest = totals.map((_, i) => product(totals.filter((_, l) => l !== i)));
  return { normaliser: product(totals), items: rest.map((r) => columns.map(() => r)), none: rest };
}

/**
 * The joint over columns of equal items. The assignments in which no two slots hold one item are counted by inclusion and
 * exclusion over the ways to group the slots: a group B of slots that hold one common item weighs
 * (-1)^(|B|-1) (|B|-1)! times the sum over the items of the product of the slots' weights, and a slot alone also has its
 * "no item" weight. `open[S]` is that sum over the slots of S, so `open` of every slot is the normaliser, and what the other
 * slots leave slot i with item x is the sum over the groups B with i of the same factor, the product of the others' weights of x
 * and `open` of the slots outside B. The sums are exact integers, equal to those of the subset DP; equal items are
 * summed once and multiplied by their number.
 */
export function solveColumns(columns: readonly ItemColumn[], none: readonly bigint[], enforce: boolean): ColumnResult {
  if (!enforce) return independent(columns, none);
  const slots = none.length;
  if (slots > MAX_CLAUSE_SLOTS) throw new RangeError(`the Item Clause joint is built for at most ${MAX_CLAUSE_SLOTS} slots`);
  const size = 1 << slots;
  const full = size - 1;
  // factor[B] = (-1)^(|B|-1) (|B|-1)!, and per column the product of the weights of the slots of B.
  const factor: bigint[] = Array.from({ length: size }, () => 1n);
  const lowest = (mask: number): number => 31 - Math.clz32(mask & -mask);
  const bits = (mask: number): number => { let n = 0; for (let m = mask; m !== 0; m &= m - 1) n += 1; return n; };
  for (let mask = 1; mask < size; mask += 1) if ((mask & (mask - 1)) !== 0) factor[mask] = (factor[mask & (mask - 1)] as bigint) * BigInt(1 - bits(mask));
  const products = columns.map((c) => {
    const of: bigint[] = [1n];
    for (let mask = 1; mask < size; mask += 1) of[mask] = (of[mask & (mask - 1)] as bigint) * (c.weights[lowest(mask)] as bigint);
    return of;
  });
  const group: bigint[] = [0n];
  for (let mask = 1; mask < size; mask += 1) {
    let total = 0n;
    for (let g = 0; g < columns.length; g += 1) total += BigInt((columns[g] as ItemColumn).count) * ((products[g] as bigint[])[mask] as bigint);
    group[mask] = (factor[mask] as bigint) * total + ((mask & (mask - 1)) === 0 ? (none[lowest(mask)] as bigint) : 0n);
  }
  const open: bigint[] = [1n];
  for (let mask = 1; mask < size; mask += 1) {
    const first = mask & -mask;
    const others = mask ^ first;
    let total = 0n;
    for (let sub = others; ; sub = (sub - 1) & others) {
      total += (group[sub | first] as bigint) * (open[others ^ sub] as bigint);
      if (sub === 0) break;
    }
    open[mask] = total;
  }
  const items = none.map((_, i) => {
    const others = full ^ (1 << i);
    return products.map((of) => {
      let total = 0n;
      for (let sub = others; ; sub = (sub - 1) & others) {
        const p = of[sub] as bigint;
        if (p !== 0n) total += (factor[sub | (1 << i)] as bigint) * p * (open[others ^ sub] as bigint);
        if (sub === 0) break;
      }
      return total;
    });
  });
  return { normaliser: open[full] as bigint, items, none: none.map((_, i) => open[full ^ (1 << i)] as bigint) };
}

/** The most slots the subset DP is built for (2^N states); the format has six. */
export const MAX_CLAUSE_SLOTS = 10;

/** The DP tables of one set of weights (the sampler walks `backward` to draw an assignment). */
export interface ClauseTables {
  readonly slots: number;
  /** forward[k][mask]: the weight of giving items 0..k-1 to the slots of mask, one item each. */
  readonly forward: readonly (readonly bigint[])[];
  /** backward[k][open]: the weight of giving items k..m-1 to some of the open slots, the rest taking no item. */
  readonly backward: readonly (readonly bigint[])[];
}

export function clauseTables(w: ClauseWeights): ClauseTables {
  const slots = w.none.length;
  if (slots > MAX_CLAUSE_SLOTS) throw new RangeError(`the Item Clause DP is built for at most ${MAX_CLAUSE_SLOTS} slots`);
  const m = (w.items[0] as readonly bigint[] | undefined)?.length ?? 0;
  const size = 1 << slots;
  const at = (i: number, j: number): bigint => (w.items[i] as readonly bigint[])[j] as bigint;

  // forward[k][mask]: the weight of giving items 0..k-1 to the slots of mask, one item each.
  const forward: bigint[][] = [Array.from({ length: size }, (_, mask) => (mask === 0 ? 1n : 0n))];
  for (let k = 0; k < m; k += 1) {
    const before = forward[k] as bigint[];
    const next = before.slice();
    for (let mask = 1; mask < size; mask += 1) {
      for (let i = 0; i < slots; i += 1) if (mask & (1 << i)) next[mask] = (next[mask] as bigint) + (before[mask & ~(1 << i)] as bigint) * at(i, k);
    }
    forward.push(next);
  }
  // backward[k][open]: the weight of giving items k..m-1 to some of the open slots, the rest taking no item.
  const backward: bigint[][] = Array.from({ length: m + 1 }, () => []);
  backward[m] = Array.from({ length: size }, (_, open) => {
    let product = 1n;
    for (let i = 0; i < slots; i += 1) if (open & (1 << i)) product *= w.none[i] as bigint;
    return product;
  });
  for (let k = m - 1; k >= 0; k -= 1) {
    const after = backward[k + 1] as bigint[];
    const row = after.slice();
    for (let open = 1; open < size; open += 1) {
      for (let i = 0; i < slots; i += 1) if (open & (1 << i)) row[open] = (row[open] as bigint) + (after[open & ~(1 << i)] as bigint) * at(i, k);
    }
    backward[k] = row;
  }
  return { slots, forward, backward };
}

export function solveItemClause(w: ClauseWeights, enforce: boolean): ClauseResult {
  const m = (w.items[0] as readonly bigint[] | undefined)?.length ?? 0;
  const seen = new Map<string, number>();
  const columns: { weights: bigint[]; count: number }[] = [];
  const columnOf = Array.from({ length: m }, (_, j) => {
    const weights = w.items.map((row) => row[j] as bigint);
    const key = weights.join();
    let g = seen.get(key);
    if (g === undefined) seen.set(key, (g = columns.push({ weights, count: 0 }) - 1));
    (columns[g] as { count: number }).count += 1;
    return g;
  });
  const { normaliser, items, none } = solveColumns(columns, w.none, enforce);
  return {
    normaliser,
    items: w.items.map((row, i) => row.map((x, j) => x * ((items[i] as bigint[])[columnOf[j] as number] as bigint))),
    none: w.none.map((x, i) => x * (none[i] as bigint)),
  };
}
