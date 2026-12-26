// `belief`: the opponent's hidden team as an exact distribution (ADR-025 section 3), a pure function
// of the shared reader's opponent state at the request. For each preview slot the model is a forme
// from the prior's forme weights (the stone-holding share for a Mega forme), and given the forme
// an ability, an item, a spread and a move set drawn independently from the prior's lists with the
// residual expanded. The slots couple only through Item Clause (exact subset DP, "no item" exempt)
// and the brought set (uniform over the subsets of the picked size that hold every settled
// Pokemon). Hard constraints from the evidence allowlist (`evidence.ts`) give a world weight 0.
// All arithmetic is exact (BigInt and `Ratio`); there is no floating point. No game rule and no
// species, item or move name is written here: rule values and lists come from the vocabulary.

import type { PublicMon, PublicSheetMon } from "@areneon/public-state";
import type { BeliefConfig } from "@areneon/schema/types/v1/belief-config.ts";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import { BeliefError, SHEET_DISAGREES } from "./error.ts";
import { enumerate, hasMatching } from "./disguise.ts";
import { type DamageCounts, type DamageEvent, type DamageCheck, type DamageRules, applyDamage, emptyDamageCounts } from "./damage.ts";
import { type SpeedCheck, type SpeedCounts, type SpeedEvent, type SpeedRules, applySpeed, emptySpeedCounts } from "./speed.ts";
import { SET_FACTS, type SlotEvidence, slotEvidence, trapEvidence } from "./evidence.ts";
import { type Dist, type Floor, OTHER_SPREAD, abilityDist, itemDist, only, parseSpreadKey, spreadDist, uniformDist, weightOf } from "./fields.ts";
import { moveModel } from "./moves.ts";
import { type MemoCounts, Recent } from "./recent.ts";
import { type MakeRatio, type SlotJoint, type SlotPlan, cellsOf, fieldMarginal, slotPlan, solveJoint, unreduced } from "./slot-plan.ts";
import { type TrapSlot, trapExclusions } from "./trapping.ts";
import { type Ratio, ONE, ZERO, add, div, greater, isZero, lcm, mul, oncePer, ratio } from "./ratio.ts";
import { BELIEF_FORMAT, type SlotSheet, type BeliefInput, type BeliefVocabulary, type DisguiseAssignment, type FormeBelief, type Marginal, type OpponentBelief, type SlotBelief, type SlotMarginal } from "./types.ts";

type PriorSpecies = UsagePrior["species"][number];
type PriorForme = PriorSpecies["formes"][number];
type RosterEntry = BeliefVocabulary["roster"][number];

/** A forme of a slot that survived the evidence, before the Item Clause. */
interface FormeWork {
  readonly id: string;
  readonly mega: boolean;
  /** w_f / D times the likelihood of the ability and move evidence: everything but the item. */
  readonly weight: Ratio;
  readonly abilities: Dist<string>;
  readonly spreads: Dist<string>;
  readonly moves: NonNullable<ReturnType<typeof moveModel>>["model"];
  /** P(item | forme) including the item evidence, for every item with a positive probability (null: no item). */
  readonly items: ReadonlyMap<string | null, Ratio>;
}

/** What a belief is computed over: the same for every request of a run. */
interface Context {
  readonly prior: UsagePrior;
  readonly config: BeliefConfig;
  readonly vocabulary: BeliefVocabulary;
  /** `vocabulary.shown_species`: the species a forme is announced as, when another. */
  readonly shown: Readonly<Record<string, string>>;
  readonly roster: ReadonlyMap<string, RosterEntry>;
  readonly items: ReadonlySet<string>;
  /** `BeliefConfig.support_floor_ppm`: 0 when the config has none. */
  readonly floor: number;
  /** The config's identity-hiding abilities. */
  readonly hiding: ReadonlySet<string>;
  readonly speciesById: ReadonlyMap<string, PriorSpecies>;
  readonly hiddenBy: ReadonlyMap<string, readonly PriorSpecies[]>;
  /** The prior entries previewed slots read (`slotSpecies`), by the id that decides them. */
  readonly entries: Map<string, PriorSpecies>;
  /** Every move of the vocabulary. */
  readonly moves: () => ReadonlySet<string>;
  readonly kept: Recent<Kept>;
}

/** What a slot's work reads of a Pokemon: all of `slotEvidence` but its name and whether it is in the brought set for sure. */
type WorkEvidence = Omit<SlotEvidence, "name" | "settled">;

/**
 * Everything a slot's work is made from besides the `Context`. `slotWork` is given this object and nothing else of the request, and
 * the key its result is kept under is this object's JSON: what is not in the key cannot be read.
 */
interface WorkInput {
  /** The id of the slot's prior entry (`Context.entries`). */
  readonly species: string;
  readonly evidence: WorkEvidence;
  /** An identity-hiding member may sit in the slot. */
  readonly mixed: boolean;
  /** Abilities the own request's trapping flags exclude, sorted; null when none. */
  readonly trap: readonly string[] | null;
  readonly sheet: PublicSheetMon | null;
}

/** A slot's work with its plan and notes, or the refusal it led to (its slot is the asker's). */
type Kept = { readonly work: readonly Omit<FormeWork, "weight" | "items">[]; readonly plan: SlotPlan; readonly notes: readonly string[] } | { readonly refused: Pick<BeliefError, "code" | "message" | "detail"> };

/** At most this many slots' works are kept by one solver. */
export const KEPT_LIMIT = 1024;

/** The floor of a prior list whose mass is `denominator`, undefined without one. */
const floorOf = (ctx: Context, denominator: number): Floor | undefined => (ctx.floor === 0 ? undefined : { denominator, ppm: ctx.floor });

const compare = (a: string | null, b: string | null): number => (a === b ? 0 : a === null ? -1 : b === null ? 1 : a < b ? -1 : 1);

function entryOf(ctx: Context, id: string, slot: number): RosterEntry {
  const entry = ctx.roster.get(id);
  if (entry === undefined) throw new BeliefError("forme_not_in_prior", "a forme of the prior is not in the vocabulary roster", slot);
  return entry;
}

/** The species the engine announces `id` as, when the table names one (own keys only). */
export const shownAs = (table: Readonly<Record<string, string>>, id: string): string | undefined => (Object.hasOwn(table, id) ? table[id] : undefined);

/** A forme that has its item fixed by the vocabulary (a Mega forme, a mask): its entry requires one. */
const fixedItem = (entry: RosterEntry): string | null => entry.required_item ?? null;

/** A Mega forme of the preview species: a forme the entry makes by a required item and that is not the species itself. */
const isMega = (species: PriorSpecies, forme: PriorForme, entry: RosterEntry): boolean => entry.required_item !== undefined && forme.id !== species.id;

/**
 * The formes the shown forme and a Mega Evolution leave possible. A Mega Evolution must be explained by a
 * Mega forme of the species with that stone. A forme the prior has no entry for that is not a Mega
 * (a forme change in battle, such as a broken Disguise) adds no forme constraint: the belief stays wider.
 */
function consistentFormes(species: PriorSpecies, ev: WorkEvidence, ctx: Context, slot: number, notes: string[]): PriorForme[] {
  const mega = (f: PriorForme): boolean => isMega(species, f, entryOf(ctx, f.id, slot));
  if (ev.mega) {
    const kept = species.formes.filter((f) => mega(f) && f.id === ev.shown && (ev.megaStone === null || entryOf(ctx, f.id, slot).required_item === ev.megaStone));
    if (kept.length === 0) throw new BeliefError("forme_not_in_prior", "no Mega forme of the species' prior entry explains the Mega Evolution", slot);
    return kept;
  }
  // Before the Evolution a stone holder is shown as the preview species, and a hidden forme as the species the engine announces it as.
  const kept = species.formes.filter((f) => ev.shown === null || f.id === ev.shown || shownAs(ctx.shown, f.id) === ev.shown || (mega(f) && ev.shown === species.id));
  if (kept.length > 0) return kept;
  notes.push(`forme_unmatched:${ev.shown}`);
  return species.formes;
}

const disagree = (message: string, slot: number | null): BeliefError => new BeliefError("evidence_has_no_support", message, slot, SHEET_DISAGREES);

/**
 * The formes the engine-sent sheet leaves possible (ADR-025 erratum E1). The sheet is the team as built: a Pokemon that holds the
 * stone of one of the species' Mega formes is that Mega forme before the Evolution (the sheet shows the preview species with the
 * stone), any other item means a forme that is not a Mega (the one the sheet names, else the preview species' own).
 */
function sheetFormes(species: PriorSpecies, formes: readonly PriorForme[], sheet: PublicSheetMon, ctx: Context, slot: number): PriorForme[] {
  const mega = (f: PriorForme): boolean => isMega(species, f, entryOf(ctx, f.id, slot));
  const holders = formes.filter((f) => mega(f) && fixedItem(entryOf(ctx, f.id, slot)) === sheet.item);
  if (holders.length > 0) return holders;
  const plain = formes.filter((f) => !mega(f));
  const named = plain.filter((f) => f.id === sheet.species);
  return named.length > 0 ? named : plain.filter((f) => f.id === species.id);
}

/**
 * The reveals of the battle must agree with the sheet: a consumed item is no reveal. An ability that differs from the sheet's is no
 * reveal either (see `changedAbility`).
 */
function checkSheet(ev: WorkEvidence, sheet: PublicSheetMon, known: ReadonlySet<string> | null, placeable: (move: string) => boolean, slot: number): void {
  if (ev.item !== null && ev.item !== sheet.item) throw disagree("a revealed item differs from the engine-sent sheet", slot);
  if (ev.megaStone !== null && ev.megaStone !== sheet.item) throw disagree("the Mega stone differs from the item of the engine-sent sheet", slot);
  if (ev.gender !== null && sheet.gender !== null && ev.gender !== sheet.gender) throw disagree("the shown gender differs from the engine-sent sheet", slot);
  // The level: the format adjusts every Pokemon to its rule table's `adjustLevel` and the engine prints the team's own level on the sheet,
  // so this check is sound only where the two agree. They do in the committed open-sheet corpus (50 and 50); a format whose teams are
  // built at another level would refuse every game here, and the check would then compare against `adjustLevel` instead.
  if (ev.level !== null && ev.level !== sheet.level) throw disagree("the shown level differs from the engine-sent sheet", slot);
  if (ev.moves.some((m) => !sheet.moves.includes(m) && (placeable(m) || (known !== null && known.has(m))))) throw disagree("a revealed move is not on the engine-sent sheet", slot);
}

/**
 * Whether the ability the Pokemon shows is another than the one the sheet says it was built with, before any Mega Evolution. The sheet is the
 * team as built, so the shown ability is then the Pokemon's ability in battle, changed by an effect of the battle (Skill Swap, Role Play,
 * Entrainment, Worry Seed, Trace and the like) that the reader keeps as the Pokemon's own because the line that shows it names no source.
 * That is no contradiction and no evidence of the set: the built ability stays the sheet's. The effect is general; no move or ability
 * name is written here.
 */
const changedAbility = (ev: WorkEvidence, sheet: PublicSheetMon | null, evolved: boolean): boolean => sheet !== null && !evolved && ev.ability !== null && ev.ability !== sheet.ability;

/** The forme-and-item weights of one slot, after the ability, item and move evidence. */
function slotWork(ctx: Context, input: WorkInput, slot: number, notes: string[], damage: SlotDamage | null, speed: SlotSpeed | null): FormeWork[] {
  const { evidence: shown, sheet } = input;
  const species = ctx.entries.get(input.species) as PriorSpecies;
  const known = input.mixed ? ctx.moves() : null;
  const flags = input.trap === null ? null : new Set(input.trap);
  // An ability that differs from the sheet's is the battle's change, not the set's: it is no evidence and the own request's trapping flags
  // (which read the ability in force) say nothing of the built one.
  const evolvedNow = shown.mega || (shown.shown !== null && species.formes.some((f) => f.id === shown.shown && isMega(species, f, entryOf(ctx, f.id, slot))));
  const changed = changedAbility(shown, sheet, evolvedNow);
  const ev: WorkEvidence = changed ? { ...shown, ability: null } : shown;
  const trap = changed ? null : flags;
  if (changed) notes.push(`ability_changed:${shown.ability}`);
  const shownFormes = consistentFormes(species, ev, ctx, slot, notes);
  const formes = sheet === null ? shownFormes : sheetFormes(species, shownFormes, sheet, ctx, slot);
  if (formes.length === 0) throw disagree("the engine-sent sheet's item and species leave no forme of the slot", slot);
  const entries = new Map(formes.map((f) => [f.id, entryOf(ctx, f.id, slot)]));
  const speciesEntry = entryOf(ctx, species.id, slot);
  const stones = new Set(species.formes.flatMap((f) => (isMega(species, f, entryOf(ctx, f.id, slot)) ? [fixedItem(entryOf(ctx, f.id, slot))] : [])).filter((s): s is string => s !== null));
  const base = species.formes.find((f) => f.id === species.id);
  const baseAbilities: Dist<string> = base === undefined ? uniformDist(speciesEntry.abilities) : abilityDist(base.abilities.entries, base.abilities.residual, speciesEntry.abilities, floorOf(ctx, base.abilities.denominator));
  const preAbilities = new Set(speciesEntry.abilities);

  // Moves the Pokemon chose: a move no consistent forme can hold (Struggle, a copied move) adds no evidence.
  const poolOf = (id: string): ReadonlySet<string> => new Set((entries.get(id) as RosterEntry).moves);
  const placeable = ev.moves.filter((m) => formes.some((f) => poolOf(f.id).has(m)));
  if (sheet !== null) {
    checkSheet(ev, sheet, known, (m) => placeable.includes(m), slot);
    notes.push(`sheet:item:${sheet.item ?? "none"}`, `sheet:ability:${sheet.ability}`, `sheet:moves:${sheet.moves.length}`);
    if (sheet.nature !== null) notes.push(`sheet:nature:${sheet.nature}`);
  }
  // Under a possible disguise a real move that no consistent forme can hold belongs to another member (Struggle, in no pool, still adds nothing).
  if (known !== null && ev.moves.some((m) => !placeable.includes(m) && known.has(m))) {
    throw new BeliefError("evidence_has_no_support", "a revealed move is in the vocabulary but no forme of the slot can hold it", slot);
  }
  for (const m of ev.moves) notes.push(placeable.includes(m) ? `move:${m}` : `move_skipped:${m}`);
  if (ev.transformed) notes.push("moves_skipped:transform");

  // An ability the Pokemon showed itself that the own request's flags rule out: the flags and the reveal cannot both hold.
  if (trap !== null && ev.ability !== null && trap.has(ev.ability)) throw new BeliefError("evidence_has_no_support", "the revealed ability contradicts the own request's trapping flags", slot);

  // The ability list in force per forme, and what the revealed ability says about each.
  const abilityOf = formes.map((f) => {
    const entry = entries.get(f.id) as RosterEntry;
    const mega = isMega(species, f, entry);
    const evolved = mega && (ev.mega || ev.shown === f.id);
    const listed = mega && !evolved ? (f.holder_abilities === undefined ? baseAbilities : abilityDist(f.holder_abilities.entries, f.holder_abilities.residual, speciesEntry.abilities, floorOf(ctx, f.holder_abilities.denominator))) : abilityDist(f.abilities.entries, f.abilities.residual, entry.abilities, floorOf(ctx, f.abilities.denominator));
    // The own request's trapping flags: abilities the engine says the shown foe cannot hold get weight 0 (the forme's weight is scaled by the share left).
    const dist = trap === null ? listed : restrict(listed, trap);
    const verdict = ev.ability === null ? "free" : evolved && preAbilities.has(ev.ability) ? "ambiguous" : weightOf(dist, ev.ability) > 0n ? "fixed" : "excluded";
    // The sheet's ability is the one the Pokemon was built with: before the Evolution it is the (holder) list's, a hard fact.
    const built = sheet === null || evolved ? null : sheet.ability;
    return { f, mega, dist, verdict, built, share: dist.total === listed.total ? ONE : ratio(dist.total, listed.total) };
  });
  const usable = ev.ability !== null && abilityOf.some((a) => a.verdict !== "excluded");
  if (ev.ability !== null) {
    const kinds = abilityOf.map((a) => a.verdict);
    notes.push(!usable ? `ability_skipped:${ev.ability}` : kinds.includes("fixed") ? `ability:${ev.ability}` : `ability_ambiguous:${ev.ability}`);
  }
  const itemUsable = ev.item !== null && ctx.items.has(ev.item);
  if (ev.item !== null) notes.push(itemUsable ? `item:${ev.item}` : `item_skipped:${ev.item}`);

  // With a sheet the move set is known; the count's prior is a factor of each forme's weight. When any forme's prior is silent on the
  // sheet's count that factor is not comparable between formes (a silent one would outweigh the others), so it is left out of all of them.
  const exact = sheet === null ? null : new Map(abilityOf.flatMap(({ f }) => {
    const pool = poolOf(f.id);
    const found = sheet.moves.every((m) => pool.has(m)) ? moveModel(f.moves, [...pool], sheet.moves, new Set(sheet.moves).size, ctx.floor) : null;
    return found === null ? [] : [[f.id, found] as const];
  }));
  const uniformCount = exact !== null && [...exact.values()].some((found) => !found.countListed);

  const work: FormeWork[] = [];
  for (const { f, mega, dist, verdict, built, share } of abilityOf) {
    const entry = entries.get(f.id) as RosterEntry;
    const pool = poolOf(f.id);
    if (dist.total === 0n) continue;
    if (sheet !== null ? !sheet.moves.every((m) => pool.has(m)) : placeable.some((m) => !pool.has(m))) continue;
    if (built !== null ? weightOf(dist, built) === 0n : usable && verdict === "excluded") continue;
    // The sheet lists exactly the set's moves; otherwise the revealed ones are in it.
    const found = exact === null ? moveModel(f.moves, [...pool], placeable, undefined, ctx.floor) : (exact.get(f.id) ?? null);
    if (found === null) continue;
    const model = { model: found.model, likelihood: uniformCount ? div(found.likelihood, found.countMass) : found.likelihood };

    // The ability the forme is in the revealed (or built) state of: a point mass when the evidence fixes it.
    const claim = built ?? (usable && verdict === "fixed" ? ev.ability : null);
    const abilityLikelihood = claim !== null ? ratio(weightOf(dist, claim), dist.total) : ONE;
    const abilities = claim !== null ? only(claim) : dist;

    const stone = fixedItem(entry);
    const full: Dist<string | null> = stone !== null ? only<string | null>(stone) : itemDist(f.items.entries, f.items.no_item, f.items.residual, ctx.vocabulary.items, stones, floorOf(ctx, f.items.denominator));
    if (full.total === 0n) throw new BeliefError("empty_distribution", "a prior item list has no mass", slot);
    const items = new Map<string | null, Ratio>();
    const shareOf = oncePer((weight) => ratio(weight, full.total));
    for (const o of full.options) {
      if (sheet !== null ? o.id !== sheet.item : itemUsable && o.id !== ev.item) continue;
      items.set(o.id, shareOf(o.weight));
    }
    if (items.size === 0) continue;

    // The sheet's nature is a hard fact (gap row `open-team-sheet-contents`: the engine sends the nature, not the Stat Points): the named
    // spreads of the other natures go, and the forme's weight carries the share left.
    const listed = spreadDist(f.spreads.entries, f.spreads.residual, floorOf(ctx, f.spreads.denominator));
    const natured = sheet === null || sheet.nature === null ? null : natureSpreads(listed, sheet.nature, ctx.vocabulary.natures?.length ?? 1);
    if (natured !== null && natured.dist.total === 0n) continue;
    const spreads = natured === null ? listed : natured.dist;
    const weight = mul(mul(mul(mul(ratio(BigInt(f.weight), BigInt(species.denominator)), abilityLikelihood), share), model.likelihood), natured === null ? ONE : natured.share);
    work.push({ id: f.id, mega, weight, abilities, spreads, moves: model.model, items });
  }
  if (work.length === 0) throw new BeliefError("evidence_has_no_support", "the evidence leaves no forme of the slot with a positive weight", slot);
  let current = work;
  if (damage !== null && damage.events.length > 0) {
    // The damage of isolated hits (ticket #1132): after every other evidence, so the candidates are the ones still possible.
    const applied = applyDamage(current, species.id, damage.events, damage.check, damage.rules, damage.counts);
    notes.push(...applied.notes);
    current = applied.formes;
  }
  if (speed !== null && speed.events.length > 0) {
    // The observed order of same-priority actions (ticket #1133): after the damage, on the candidates it left.
    const applied = applySpeed(current, species.id, speed.events, speed.check, speed.rules, speed.counts);
    notes.push(...applied.notes);
    current = applied.formes;
  }
  return current;
}

/**
 * A spread list given the nature the sheet names: the named spreads of that nature and the "other spread" entry (its nature is
 * the sheet's), with the probability of the nature under the list. The "other" entry holds ONE nature of `natures` (1 when the
 * vocabulary lists none), so against the named spreads it counts for 1 / natures of its weight: the named weights are scaled by
 * `natures` to stay integers, which makes the returned weights the posterior's and `share` = their sum over `total * natures`.
 * (The nature is hard evidence of the open-sheet format, gap row `open-team-sheet-contents`.)
 */
export function natureSpreads(listed: Dist<string>, nature: string, natures: number): { dist: Dist<string>; share: Ratio } {
  const scale = BigInt(natures);
  const options = listed.options.flatMap((o) => (o.id === OTHER_SPREAD ? [o] : parseSpreadKey(o.id)?.nature === nature ? [{ id: o.id, weight: o.weight * scale }] : []));
  const total = options.reduce((sum, o) => sum + o.weight, 0n);
  return { dist: { total, options }, share: total === 0n ? ZERO : ratio(total, listed.total * scale) };
}

/** The options of a distribution that are not in `excluded`. */
function restrict(dist: Dist<string>, excluded: ReadonlySet<string>): Dist<string> {
  const options = dist.options.filter((o) => !excluded.has(o.id));
  return options.length === dist.options.length ? dist : { total: options.reduce((sum, o) => sum + o.weight, 0n), options };
}

/** Subsets of `n` of the picked size that hold the `settled` Pokemon: C(n - settled, picked - settled). */
function subsetCount(n: number, picked: number, settled: number): bigint {
  let count = 1n;
  const free = n - settled;
  const take = picked - settled;
  for (let k = 0; k < take; k += 1) count = (count * BigInt(free - k)) / BigInt(k + 1);
  return count;
}

/** Marginals as a sorted list of the options with a positive probability. */
function marginalList<T extends string | null>(totals: ReadonlyMap<T, Ratio>): Marginal<T>[] {
  return [...totals].filter(([, p]) => !isZero(p)).map(([id, p]) => ({ id, p })).sort((a, b) => compare(a.id, b.id));
}

const mode = <T extends string | null>(list: readonly Marginal<T>[]): T => list.reduce((best, m) => (m.p !== best.p && greater(m.p, best.p) ? m : best)).id;

interface Chosen {
  readonly species: PriorSpecies;
  readonly ev: SlotEvidence;
  /** The species (or one of its formes) has an identity-hiding ability in the vocabulary. */
  readonly hides: boolean;
  /** Abilities the own request's trapping flags exclude for this slot, null when none. */
  readonly trap: ReadonlySet<string> | null;
  /** The fixed-word notes of those exclusions. */
  readonly trapNotes: readonly string[];
  /** The damage events about this slot and the check that answers them, null when the evidence is off. */
  readonly damage: SlotDamage | null;
  /** The speed events about this slot and the check that answers them, null when the evidence is off. */
  readonly speed: SlotSpeed | null;
  /** The slot's entry of the engine-sent team sheet (open-sheet formats), null without a sheet. */
  readonly sheet: PublicSheetMon | null;
}

/** The speed-order evidence of one slot: its events, the port, the reviewed rules and the counts the work adds to. */
interface SlotSpeed {
  readonly events: readonly SpeedEvent[];
  readonly check: SpeedCheck;
  readonly rules: SpeedRules;
  readonly counts: SpeedCounts;
}

/** The damage evidence of one slot: its events, the port, the reviewed rules and the counts the work adds to. */
interface SlotDamage {
  readonly events: readonly DamageEvent[];
  readonly check: DamageCheck;
  readonly rules: DamageRules;
  readonly counts: DamageCounts;
}

interface Solved {
  readonly slots: SlotBelief[];
  /** The Item Clause DP total over the integer cells. */
  readonly normaliser: bigint;
  /** The product of the slots' integerising scales: the joint weight of the assignment is normaliser / scale. */
  readonly scale: bigint;
}

/**
 * The evidence of every slot when the shown positions `shown` are assigned to the slots `target`
 * (aligned). The shown forme, level and gender stay with the position (they are the details of the
 * Pokemon it is shown as); the moves, item, ability, Transform and Mega evidence go to the assigned slot.
 */
function attribute(own: readonly SlotEvidence[], shown: readonly number[], target: readonly number[]): { evs: SlotEvidence[]; notes: string[][] } {
  const source = new Map(target.map((slot, k) => [slot, shown[k] as number]));
  const notes: string[][] = own.map(() => []);
  const evs = own.map((e, s): SlotEvidence => {
    const from = source.get(s);
    if (from === s) return e;
    if (from !== undefined) {
      const f = own[from] as SlotEvidence;
      (notes[s] as string[]).push(`disguise_of:${from}`);
      return { ...e, settled: true, item: f.item, ability: f.ability, moves: f.moves, transformed: f.transformed, mega: f.mega, megaStone: f.megaStone };
    }
    if (!e.settled) return e;
    (notes[s] as string[]).push(`disguised_by:${target[shown.indexOf(s)] as number}`);
    return { ...e, settled: false, item: null, ability: null, moves: [], transformed: false, mega: false, megaStone: null };
  });
  return { evs, notes };
}

function solve(ctx: Context, chosen: readonly Chosen[], memo: Map<string, Kept>, mixed: boolean, evs: readonly SlotEvidence[], extra: readonly (readonly string[])[], required: ReadonlySet<number>, picked: number, clause: boolean, make: MakeRatio): Solved | null {
  const n = chosen.length;
  const got = evs.map((ev, i) => workOf(ctx, chosen, memo, mixed, i, ev));
  const plans = got.map((g) => g.plan);
  const scale = plans.reduce((all, plan) => all * plan.scale, 1n);
  const joint = solveJoint(plans, clause, make);
  if (joint === null) return null;
  const Z = joint.normaliser;

  const slots: SlotBelief[] = got.map(({ work, plan, notes }, i) => {
    const { items, formes: weights } = joint.slots[i] as SlotJoint;
    const formes = work.map((w, k): FormeBelief => ({ id: w.id, mega: w.mega, p: make(weights[k] as bigint, Z), abilities: w.abilities, spreads: w.spreads, moves: w.moves })).filter((f) => !isZero(f.p));
    const abilities = fieldMarginal(plan.abilities, weights, Z, make);
    const spreads = fieldMarginal(plan.spreads, weights, Z, make);
    const moves = fieldMarginal(plan.moves, weights, Z, make);
    const ev = evs[i] as SlotEvidence;
    const species = (chosen[i] as Chosen).species;
    const isSettled = required.has(i);
    return {
      index: i,
      species: species.id,
      shown: { name: ev.name, species: ev.shown, level: ev.level, gender: ev.gender },
      settled: isSettled,
      p_brought: isSettled ? ONE : ratio(BigInt(picked - required.size), BigInt(n - required.size)),
      formes,
      abilities,
      items,
      moves,
      spreads,
      mode: { forme: mode(formes.map((f) => ({ id: f.id, p: f.p }))), ability: mode(abilities), item: mode(items) },
      cells: cellsOf(plan),
      ...sheetOf((chosen[i] as Chosen).sheet),
      constraints: [`species:${species.id}`, ...(ev.shown === null ? [] : [`forme:${ev.shown}`]), ...(ev.level === null ? [] : [`level:${ev.level}`]), ...(ev.gender === null ? [] : [`gender:${ev.gender}`]), ...(ev.mega ? [`mega:${ev.megaStone ?? "unknown"}`] : []), ...(isSettled ? ["settled"] : []), ...(extra[i] as readonly string[]), ...(chosen[i] as Chosen).trapNotes, ...notes],
    };
  });
  return { slots, normaliser: Z, scale };
}

/** The work of slot `i` under the evidence `ev`, or a thrown refusal. */
function workOf(ctx: Context, chosen: readonly Chosen[], memo: Map<string, Kept>, mixed: boolean, i: number, ev: SlotEvidence): Exclude<Kept, { refused: unknown }> {
  const { species, trap, damage, speed, sheet } = chosen[i] as Chosen;
  const { name: _name, settled: _settled, ...evidence } = ev;
  const input: WorkInput = { species: species.id, evidence, mixed, trap: trap === null ? null : [...trap].sort(), sheet };
  const made = (): Kept => {
    const notes: string[] = [];
    try {
      const work = slotWork(ctx, input, i, notes, damage, speed);
      return { work: work.map(({ id, mega, abilities, spreads, moves }) => ({ id, mega, abilities, spreads, moves })), plan: slotPlan(work), notes };
    } catch (e) {
      if (!(e instanceof BeliefError)) throw e;
      return { refused: { code: e.code, message: e.message, detail: e.detail } };
    }
  };
  const key = JSON.stringify(input);
  let hit: Kept;
  if (damage === null && speed === null) hit = ctx.kept.of(key, made);
  else {
    // The engine-backed checks count what they are asked: their work is one belief's, per slot.
    const own = `${i}|${key}`;
    hit = memo.get(own) ?? made();
    memo.set(own, hit);
  }
  if ("refused" in hit) throw new BeliefError(hit.refused.code, hit.refused.message, i, hit.refused.detail);
  return hit;
}

/** The `sheet` key of a slot's belief: present only when the slot was constrained by an engine-sent sheet, so a closed belief keeps its bytes. */
const sheetOf = (sheet: PublicSheetMon | null): { sheet?: SlotSheet } => (sheet === null ? {} : { sheet: { item: sheet.item, ability: sheet.ability, moves: [...sheet.moves].sort(), nature: sheet.nature, gender: sheet.gender, level: sheet.level } });

/** The belief mixed over the assignments: each marginal is the sum of the assignments' marginals weighted by p. */
function mixSlot(i: number, list: readonly DisguiseAssignment[]): SlotMarginal {
  const slotsOf = list.map((a) => a.slots[i] as SlotBelief);
  const first = slotsOf[0] as SlotBelief;
  if (list.length === 1) {
    // One assignment has probability 1: its own numbers. The slot lists its formes in the prior's order and the marginal in the order of
    // the ids, and the first of equally likely formes is the mode: it is taken again.
    const { formes: listed, cells: _cells, ...own } = first;
    const formes = listed.map(({ id, mega, p }) => ({ id, mega, p })).sort((a, b) => compare(a.id, b.id));
    return { ...own, mode: { ...own.mode, forme: mode(formes) }, formes };
  }
  const fold = <K extends string | null>(pick: (s: SlotBelief) => readonly Marginal<K>[]): Marginal<K>[] => {
    const out = new Map<K, Ratio>();
    slotsOf.forEach((s, k) => {
      for (const m of pick(s)) out.set(m.id, add(out.get(m.id) ?? ZERO, mul((list[k] as DisguiseAssignment).p, m.p)));
    });
    return marginalList(out);
  };
  const formeP = new Map<string, Ratio>();
  const megaOf = new Map<string, boolean>();
  slotsOf.forEach((s, k) => {
    for (const f of s.formes) {
      formeP.set(f.id, add(formeP.get(f.id) ?? ZERO, mul((list[k] as DisguiseAssignment).p, f.p)));
      megaOf.set(f.id, f.mega);
    }
  });
  const formes = [...formeP].map(([id, p]) => ({ id, mega: megaOf.get(id) as boolean, p })).sort((a, b) => compare(a.id, b.id));
  const abilities = fold((s) => s.abilities);
  const items = fold((s) => s.items);
  const common = first.constraints.filter((c) => slotsOf.every((s) => s.constraints.includes(c)));
  return {
    index: i,
    species: first.species,
    shown: first.shown,
    settled: slotsOf.every((s) => s.settled),
    p_brought: slotsOf.reduce((sum, s, k) => add(sum, mul((list[k] as DisguiseAssignment).p, s.p_brought)), ZERO),
    abilities,
    items,
    moves: fold((s) => s.moves),
    spreads: fold((s) => s.spreads),
    mode: { forme: mode(formes), ability: mode(abilities), item: mode(items) },
    formes,
    ...(first.sheet === undefined ? {} : { sheet: first.sheet }),
    constraints: common,
  };
}

/** The prior species the engine announces as another species, grouped by the species they are shown as (prior order). */
export function hiddenSpecies(prior: UsagePrior, shown: Readonly<Record<string, string>>): Map<string, PriorSpecies[]> {
  const out = new Map<string, PriorSpecies[]>();
  for (const s of prior.species) {
    const as = shownAs(shown, s.id);
    if (as === undefined || as === s.id) continue;
    out.set(as, [...(out.get(as) ?? []), s]);
  }
  return out;
}

/**
 * The prior entry a preview slot reads. The engine announces a hidden forme as another species until a reveal (a
 * Greninja-Bond is shown as Greninja), so a slot shown as `id` may hold the shown species (`own`, when the prior has it) or any
 * prior species shown as it (`hidden`). With no hidden species the slot reads `own` unchanged. Otherwise the slot reads one entry
 * named `id` whose formes are those of every candidate, each candidate species holding an equal share (the prior states the forme
 * shares within a species, not shares between species): a forme's weight is its own over its species' denominator, put on the
 * common denominator `lcm(denominators) * candidates`.
 */
export function slotSpecies(id: string, own: PriorSpecies | undefined, hidden: readonly PriorSpecies[], slot: number | null = null): PriorSpecies {
  if (own === undefined && hidden.length === 0) throw new BeliefError("species_not_in_prior", "a previewed species has no entry in the usage prior", slot);
  if (hidden.length === 0) return own as PriorSpecies;
  const parts = own === undefined ? hidden : [own, ...hidden];
  const ids = parts.flatMap((p) => p.formes.map((f) => f.id));
  if (new Set(ids).size !== ids.length) throw new BeliefError("forme_not_in_prior", "a hidden forme's species shares a forme with the species it is shown as", slot);
  const common = parts.reduce((l, p) => lcm(l, BigInt(p.denominator)), 1n);
  const denominator = common * BigInt(parts.length);
  const formes = parts.flatMap((p) => p.formes.map((f) => ({ ...f, weight: BigInt(f.weight) * (common / BigInt(p.denominator)) })));
  const unsafe = (n: bigint): boolean => n > BigInt(Number.MAX_SAFE_INTEGER);
  if (unsafe(denominator) || formes.some((f) => unsafe(f.weight))) throw new BeliefError("species_not_in_prior", "the shown species and its hidden formes have no common scale within the prior's integers", slot);
  return { id, denominator: Number(denominator), formes: formes.map((f) => ({ ...f, weight: Number(f.weight) })) as PriorSpecies["formes"] };
}

/** What changes from request to request of a `BeliefInput`. */
export type BeliefRequest = Omit<BeliefInput, "prior" | "vocabulary" | "config">;

/** The belief over one prior, vocabulary and config. It keeps the work of the Pokemon it has seen, which never changes a result. */
export interface BeliefSolver {
  /** The belief at a request, every probability in lowest terms. */
  belief(request: BeliefRequest): OpponentBelief;
  /**
   * The same belief with fractions that need not be in lowest terms: every probability has the value `belief` gives it, and the
   * integers of its fraction may be a common multiple. For a reader of values only, as the opponent sheet block is (it rounds,
   * compares with zero and one, and sorts what it rounded); never for one that prints or hashes a fraction.
   */
  values(request: BeliefRequest): OpponentBelief;
  /** How often a Pokemon's work was asked for and made (a diagnostic). */
  memo(): MemoCounts;
}

/** A solver over records that do not change while it lives, keeping at most `limit` slots' works. */
export function createBeliefSolver({ prior, vocabulary, config }: Pick<BeliefInput, "prior" | "vocabulary" | "config">, limit = KEPT_LIMIT): BeliefSolver {
  let moves: ReadonlySet<string> | undefined;
  const ctx: Context = {
    prior,
    config,
    vocabulary,
    shown: vocabulary.shown_species,
    roster: new Map(vocabulary.roster.map((r) => [r.id, r])),
    items: new Set(vocabulary.items),
    floor: config.support_floor_ppm ?? 0,
    hiding: new Set(config.identity_hiding_abilities),
    speciesById: new Map(prior.species.map((s) => [s.id, s])),
    hiddenBy: hiddenSpecies(prior, vocabulary.shown_species),
    entries: new Map(),
    moves: () => (moves ??= new Set(vocabulary.roster.flatMap((r) => r.moves))),
    kept: new Recent(limit),
  };
  return { belief: (request) => believe(ctx, request, ratio), values: (request) => believe(ctx, request, unreduced), memo: () => ctx.kept.counts() };
}

/** The belief at one request (`BeliefSolver.belief`). */
export const belief = (input: BeliefInput): OpponentBelief => createBeliefSolver(input).belief(input);

/** The belief at one request with fractions that need not be in lowest terms (`BeliefSolver.values`). */
export const beliefValues = (input: BeliefInput): OpponentBelief => createBeliefSolver(input).values(input);

function believe(ctx: Context, request: BeliefRequest, make: MakeRatio): OpponentBelief {
  const { prior, vocabulary, config, hiding, speciesById, hiddenBy } = ctx;
  const { opponent, flags, trapping, damage, speed } = request;
  if (flags.length > 0) throw new BeliefError("reader_flagged", "the reader flagged a line of this channel");
  if (prior.format_id !== vocabulary.format_id || prior.engine_data_hash !== vocabulary.engine_data_hash) {
    throw new BeliefError("format_mismatch", "the usage prior is for another format or engine data than the vocabulary");
  }
  if (prior.vocabulary_hash !== vocabulary.vocabulary_hash) {
    throw new BeliefError("format_mismatch", "the usage prior was derived against another team vocabulary than this one");
  }
  // The reader's half shows what is on a Pokemon now: read as a set it would make wrong evidence. A defect of the caller, never a refusal.
  if (opponent.set_facts !== SET_FACTS && opponent.roster.some((mon) => mon.brought === true)) throw new TypeError("the opponent's half does not say what the sets hold (setFactsSide)");
  const clause = vocabulary.rules.item_clause;
  if (clause !== undefined && clause !== 1) throw new BeliefError("item_clause_unsupported", "the rule table's Item Clause is neither absent nor 1");
  const mons: readonly PublicMon[] = opponent.roster;
  const picked = vocabulary.rules.picked_team_size;
  if (mons.some((m) => m.phantom === true)) throw new BeliefError("reader_flagged", "the reader holds a phantom entry (an Illusion twin)");
  if (mons.length < vocabulary.rules.min_team_size || mons.length > vocabulary.rules.max_team_size || picked < 1 || picked > mons.length) {
    throw new BeliefError("team_size", "the opponent's preview is not a team of the format");
  }
  const sheets = opponent.sheet;
  if (sheets !== undefined && sheets.length !== mons.length) throw disagree("the engine-sent sheet does not list the previewed team", null);
  let chosen = mons.map((mon, slot): Chosen => {
    const own = speciesById.get(mon.base_species) ?? (mon.species === null ? undefined : speciesById.get(mon.species));
    // The id decides the entry: `own` is the prior's species of that id, if it has one.
    const id = own?.id ?? mon.base_species;
    const species = ctx.entries.get(id) ?? slotSpecies(id, own, hiddenBy.get(id) ?? [], slot);
    ctx.entries.set(id, species);
    const ids = [species.id, ...species.formes.map((f) => f.id)];
    const sheet = sheets?.[slot] ?? null;
    if (sheet !== null) {
      if (!ids.includes(sheet.species)) throw disagree("the engine-sent sheet's species is not the previewed species", slot);
      if (sheet.item !== null && !ctx.items.has(sheet.item)) throw disagree("the engine-sent sheet's item is not an item of the format", slot);
      if (sheet.nature !== null && vocabulary.natures !== undefined && !vocabulary.natures.some((n) => n.id === sheet.nature)) throw disagree("the engine-sent sheet's nature is not a nature of the format", slot);
    }
    // With a sheet the ability the Pokemon was built with decides whether it can hide its identity.
    const hides = sheet === null ? ids.some((id) => ctx.roster.get(id)?.abilities.some((a) => hiding.has(a))) : hiding.has(sheet.ability);
    return { species, ev: slotEvidence(mon), hides, trap: null, trapNotes: [], damage: null, speed: null, sheet };
  });

  // The shown positions (in play, so in the brought set if they are what they seem) and the hiding members still unrevealed.
  const own = chosen.map((c) => c.ev);
  const shown = own.flatMap((e, i) => (e.settled ? [i] : []));
  if (shown.length > picked) throw new BeliefError("brought_exceeds_picked", "more Pokemon have been in play than the picked team size");
  const hidingSlots = chosen.flatMap((c, i) => (c.hides ? [i] : []));
  const unsettled = hidingSlots.filter((i) => !(own[i] as SlotEvidence).settled);
  const mixed = unsettled.length > 0 && shown.length > 0;

  // The own request's trapping flags (ticket #1127). Not under a disguise mixture: the shown foe may be another member.
  // Asked of the check at every request, never kept: a caller that keeps blocks learns from these calls which answers a block was built from.
  let trapConstraints: readonly string[] = [];
  if (trapping != null && trapping.observed.length > 0) {
    const found = trapExclusions(trapping, mons.map((mon, index): TrapSlot => ({ index, ...trapEvidence(mon, ctx.roster, !mixed) })));
    trapConstraints = found.constraints;
    chosen = chosen.map((c, i) => ({ ...c, trap: found.excluded.get(i) ?? null, trapNotes: found.notes.get(i) ?? [] }));
  }

  // The isolated hits (ticket #1132). Not under a disguise mixture: the evidence of a shown position may belong to another member.
  const rules = config.damage_evidence;
  const counts = emptyDamageCounts();
  if (damage != null && rules !== undefined && !mixed) {
    chosen = chosen.map((c, i) => {
      const events = damage.events.filter((e) => e.slot === i);
      return events.length === 0 ? c : { ...c, damage: { events, check: damage, rules, counts } };
    });
  }

  // The observed order of same-priority actions (ticket #1133). Not under a disguise mixture, for the same reason.
  const speedRules = config.speed_evidence;
  const speedCounts = emptySpeedCounts();
  if (speed != null && speedRules !== undefined && !mixed) {
    chosen = chosen.map((c, i) => {
      const events = speed.events.filter((e) => e.slot === i);
      return events.length === 0 ? c : { ...c, speed: { events, check: speed, rules: speedRules, counts: speedCounts } };
    });
  }

  const memo = new Map<string, Kept>();

  // Which slot each shown position may belong to: itself, or an unsettled hiding member, when the evidence can sit there.
  let targets: number[][] = [shown];
  if (mixed) {
    const options = shown.map((p) => [p, ...unsettled].filter((s) => {
      try {
        const { evs } = attribute(own, [p], [s]);
        workOf(ctx, chosen, memo, mixed, s, evs[s] as SlotEvidence);
        return true;
      } catch (e) {
        if (!(e instanceof BeliefError)) throw e;
        return false;
      }
    }));
    if (!hasMatching(options)) throw new BeliefError("evidence_has_no_support", "no assignment of the shown Pokemon to the preview slots explains the evidence");
    const list = enumerate(options, new Set(unsettled), config.max_disguise_assignments);
    if (list === null) throw new BeliefError("disguise_assignments_exceeded", "more disguise assignments than the reviewed bound");
    targets = list;
  }

  const solved: { target: readonly number[]; result: Solved; extra: readonly (readonly string[])[] }[] = [];
  let firstError: BeliefError | null = null;
  for (const target of targets) {
    const { evs, notes } = attribute(own, shown, target);
    try {
      const result = solve(ctx, chosen, memo, mixed, evs, notes, new Set(target), picked, clause === 1, make);
      if (result !== null) solved.push({ target, result, extra: notes });
    } catch (e) {
      // With one candidate the refusal is the belief's; among several, an assignment the evidence rules out is dropped.
      if (!(e instanceof BeliefError) || !mixed || (e.code !== "evidence_has_no_support" && e.code !== "forme_not_in_prior")) throw e;
      firstError ??= e;
    }
  }
  if (solved.length === 0) {
    throw firstError ?? new BeliefError("evidence_has_no_support", "the evidence and the Item Clause leave no world with a positive weight");
  }

  // Integer weights on one scale: an assignment's joint weight is normaliser / scale, so multiply by lcm(scales) / scale.
  const common = solved.reduce((l, s) => lcm(l, s.result.scale), 1n);
  const weights = solved.map((s) => s.result.normaliser * (common / s.result.scale));
  const total = weights.reduce((a, b) => a + b, 0n);
  const assignments: DisguiseAssignment[] = solved.map((s, k) => ({
    moved: shown.flatMap((position, j) => ((s.target[j] as number) === position ? [] : [{ position, slot: s.target[j] as number }])),
    weight: weights[k] as bigint,
    p: ratio(weights[k] as bigint, total),
    normaliser: s.result.normaliser,
    required: [...s.target].sort((a, b) => a - b),
    slots: s.result.slots,
  }));

  const certain = assignments.reduce<number[]>((acc, a) => acc.filter((i) => a.required.includes(i)), assignments[0]?.required.slice() ?? []);
  let slots: SlotMarginal[] | undefined;
  return {
    format: BELIEF_FORMAT,
    // Mixing the assignments is most of the work of an unsettled disguise, and its block is refused without them: mixed when read.
    get slots() {
      return (slots ??= mons.map((_, i) => mixSlot(i, assignments)));
    },
    assignments,
    disguise: { hiding: hidingSlots, unsettled, positions: mixed ? shown : [], total },
    itemClause: { enforced: clause === 1 },
    brought: { picked, settled: certain, subsets: subsetCount(mons.length, picked, shown.length) },
    sampling: { level: vocabulary.rules.adjust_level, max_legality_redraws: config.max_legality_redraws },
    damage: { enabled: damage != null && rules !== undefined && !mixed, ...counts },
    speed: { enabled: speed != null && speedRules !== undefined && !mixed, ...speedCounts },
    constraints: [clause === 1 ? "item_clause:1" : "item_clause:absent", `brought:picked=${picked}`, ...trapConstraints, ...(assignments.length > 1 ? [`disguise:assignments=${assignments.length}`] : [])],
  };
}
