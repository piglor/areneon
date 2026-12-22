// What the Item Clause joint and the marginals read of one slot's evidence work, in whole numbers on one denominator.
//
// A slot's formes, items and field shares are fractions. Here each family is put on the least common denominator of its members
// once, so everything after it is sums and products of integers, and each result is one fraction whose denominator is known.
// Options that every forme weighs alike (most items and moves of a list with a residual or a floor) are one class and are
// computed once. A plan is a pure function of the slot's work.

import type { Dist } from "./fields.ts";
import { solveColumns } from "./item-clause.ts";
import { type Ratio, ZERO, integerise, isZero, mul, oncePer, ratio } from "./ratio.ts";
import type { Cell, Marginal } from "./types.ts";

/** The parts of a forme's work a plan reads. */
export interface PlannedForme {
  readonly id: string;
  readonly weight: Ratio;
  readonly abilities: Dist<string>;
  readonly spreads: Dist<string>;
  readonly moves: { readonly inclusion: readonly Marginal<string>[] };
  readonly items: ReadonlyMap<string | null, Ratio>;
}

/**
 * How a probability is made from its numerator and denominator: `ratio` gives it in lowest terms; `unreduced` keeps the two
 * integers as they are. The value is the same. Rounding, a comparison and "is it zero" or "is it one" read only the value.
 */
export type MakeRatio = (num: bigint, den: bigint) => Ratio;
export const unreduced: MakeRatio = (num, den) => ({ num, den });

/** Options that every forme weighs alike: each forme's integer weight of one of them, in the order of the work. */
type Weights = readonly bigint[];

/** One field (abilities, spreads or moves) of a slot over its formes. */
interface FieldPlan {
  /** The options, sorted by id, each with its class. */
  readonly options: readonly { readonly id: string; readonly at: number }[];
  readonly classes: readonly Weights[];
  /** The denominator of every weight. */
  readonly scale: bigint;
  /** Per class: the share in each forme as the forme's own list has it, in lowest terms. */
  readonly shares: readonly (readonly Ratio[])[];
}

export interface SlotPlan {
  /** The (forme, item) cells with their integer weights, and the scale that made them integers. */
  readonly cells: readonly Cell[];
  readonly scale: bigint;
  /** The items with a positive weight ("no item" first, then by id) and the class of each; class 0 is of the items it cannot hold. */
  readonly items: readonly (string | null)[];
  readonly classOf: ReadonlyMap<string | null, number>;
  readonly classes: readonly { readonly total: bigint; readonly formes: Weights }[];
  readonly abilities: FieldPlan;
  readonly spreads: FieldPlan;
  readonly moves: FieldPlan;
}

/** "No item" first, then by id (a list never holds an id twice). */
const compare = (a: string | null, b: string | null): number => (a === null || (b !== null && a < b) ? -1 : 1);

/** Numbers equal lists of integers by first appearance. */
function classifier(): { of(weights: Weights): number; readonly classes: Weights[] } {
  const seen = new Map<string, number>();
  const classes: Weights[] = [];
  return {
    classes,
    of(weights) {
      const key = weights.join();
      let at = seen.get(key);
      if (at === undefined) seen.set(key, (at = classes.push(weights) - 1));
      return at;
    },
  };
}

function fieldPlan(lists: readonly (readonly Marginal<string>[])[]): FieldPlan {
  const rows = new Map<string, Ratio[]>();
  lists.forEach((list, k) => {
    for (const { id, p } of list) {
      let row = rows.get(id);
      if (row === undefined) rows.set(id, (row = lists.map(() => ZERO)));
      row[k] = p;
    }
  });
  const ids = [...rows.keys()].sort(compare);
  const { scale, weights } = integerise(ids.flatMap((id) => rows.get(id) as Ratio[]));
  const { of, classes } = classifier();
  const shares: Ratio[][] = [];
  const options = ids.map((id, n) => {
    const at = of(weights.slice(n * lists.length, (n + 1) * lists.length));
    shares[at] ??= rows.get(id) as Ratio[];
    return { id, at };
  });
  return { options, classes, scale, shares };
}

const sharesOf = (dist: Dist<string>): Marginal<string>[] => dist.options.map((o) => ({ id: o.id, p: ratio(o.weight, dist.total) }));

/** The plan of a slot's work. */
export function slotPlan(work: readonly PlannedForme[]): SlotPlan {
  const raw = work.flatMap((w, forme) => {
    const weightOf = oncePer((num, den) => mul(w.weight, { num, den }));
    return [...w.items].map(([item, p]) => ({ forme, item, p: weightOf(p.num, p.den) }));
  }).filter((c) => !isZero(c.p));
  const { scale, weights } = integerise(raw.map((c) => c.p));
  const cells = raw.map((c, k): Cell => ({ forme: (work[c.forme] as PlannedForme).id, item: c.item, weight: weights[k] as bigint }));
  const parts = new Map<string | null, bigint[]>();
  raw.forEach((c, k) => {
    let part = parts.get(c.item);
    if (part === undefined) parts.set(c.item, (part = work.map(() => 0n)));
    part[c.forme] = weights[k] as bigint;
  });
  const { of, classes } = classifier();
  of(work.map(() => 0n));
  const items = [...parts.keys()].sort(compare);
  const classOf = new Map(items.map((item) => [item, of(parts.get(item) as bigint[])]));
  return {
    cells,
    scale,
    items,
    classOf,
    classes: classes.map((formes) => ({ total: formes.reduce((a, b) => a + b, 0n), formes })),
    abilities: fieldPlan(work.map((w) => sharesOf(w.abilities))),
    spreads: fieldPlan(work.map((w) => sharesOf(w.spreads))),
    moves: fieldPlan(work.map((w) => w.moves.inclusion)),
  };
}

/** What the Item Clause joint of all slots says of one slot. */
export interface SlotJoint {
  readonly items: readonly Marginal<string | null>[];
  /** Per forme of the work: its joint weight, over the normaliser. */
  readonly formes: readonly bigint[];
}

/** The joint of the slots under the Item Clause (`enforce`) or without it, or null when no world has weight. */
export function solveJoint(plans: readonly SlotPlan[], enforce: boolean, make: MakeRatio): { normaliser: bigint; slots: SlotJoint[] } | null {
  // The items every slot weighs alike are one column.
  const { of, classes: keys } = classifier();
  const columnOf = new Map<string, number>();
  const counts: number[] = [];
  for (const item of new Set(plans.flatMap((plan) => plan.items))) {
    if (item === null) continue;
    const column = of(plans.map((plan) => BigInt(plan.classOf.get(item) ?? 0)));
    counts[column] = (counts[column] ?? 0) + 1;
    columnOf.set(item, column);
  }
  type ItemClass = SlotPlan["classes"][number];
  // Per column, and for "no item": each slot's class.
  const columns = keys.map((classes) => plans.map((plan, i) => plan.classes[Number(classes[i])] as ItemClass));
  const none = plans.map((plan) => plan.classes[plan.classOf.get(null) ?? 0] as ItemClass);
  const solved = solveColumns(columns.map((column, g) => ({ weights: column.map((c) => c.total), count: counts[g] as number })), none.map((c) => c.total), enforce);
  const { normaliser } = solved;
  if (normaliser === 0n) return null;
  const slots = plans.map((plan, i): SlotJoint => {
    // What the other slots leave this one: with an item of each column, and with no item.
    const rest = solved.items[i] as readonly bigint[];
    const restNone = solved.none[i] as bigint;
    const own = columns.map((column) => column[i] as ItemClass);
    const bare = none[i] as ItemClass;
    const shares = own.map((c, g) => make(c.total * (rest[g] as bigint), normaliser));
    const noneShare = make(bare.total * restNone, normaliser);
    const times = own.map((_, g) => BigInt(counts[g] as number) * (rest[g] as bigint));
    const formes = bare.formes.map((w, k) => own.reduce((sum, c, g) => sum + (c.formes[k] as bigint) * (times[g] as bigint), w * restNone));
    const items = plan.items.map((item) => ({ id: item, p: item === null ? noneShare : (shares[columnOf.get(item) as number] as Ratio) }));
    return { items: items.filter((m) => !isZero(m.p)), formes };
  });
  return { normaliser, slots };
}

/** A field's marginal over the formes: each forme's share times its joint weight, summed, over the normaliser. */
export function fieldMarginal(field: FieldPlan, formes: readonly bigint[], normaliser: bigint, make: MakeRatio): Marginal<string>[] {
  // A forme that holds all the weight gives its own list.
  const sure = formes.indexOf(normaliser);
  const den = normaliser * field.scale;
  const found = field.classes.map((weights, at) => (sure >= 0 ? ((field.shares[at] as readonly Ratio[])[sure] as Ratio) : make(weights.reduce((sum, w, k) => sum + w * (formes[k] as bigint), 0n), den)));
  return field.options.map(({ id, at }) => ({ id, p: found[at] as Ratio })).filter((m) => !isZero(m.p));
}
