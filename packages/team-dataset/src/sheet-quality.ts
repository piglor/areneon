// How well each closed-game sheet source predicts the true sheet, on the very block the policy reads (evaluation-only, descriptive, never deciding).
//
// The opponent's REAL team is read here as a test oracle and nowhere else: no source file imports this module (a source scan holds that), and what it
// returns holds counts and integer ppm, never a set, a name or a hash of a team.
//
// Four sources are judged at four points of closed games, for both seats:
//  - `belief`: the block the production builder gives at the point (the closed-sheet prior, the block's own belief config, the trapping check);
//  - `prior`: the same builder's block at the seat's Team Preview request, which holds no evidence;
//  - `revealed-only`: the block of the battle's shown facts;
//  - `rule`: the scripted baseline's fixed assumed set (item, ability and nature; a point prediction, so it has no log-loss and no move row).
// The points are Team Preview and the seat's first, third and fifth move request (one a turn). A game that ends earlier has no such point.
//
// Conventions:
//  - A block is built with no cut (every entry with a rounded ppm above zero), in the block's own order (ppm descending, then id), so `coverage_ppm[k - 1]`
//    is the share of true values among the entries the encoder would be given at that `k`. For moves the share is over every true move, so its value at 4 is
//    the move-set recall at 4.
//  - `top1_ppm` is the expected hit under a uniform tie-break among the entries tied at the highest ppm. A field with no entry (unknown) is a miss.
//  - `log_loss_micro` is the mean of -ln(ppm / 10^6) of the true value in micro-nats, over the true values with an entry; the others are counted in `no_mass`.
//  - `bins` and `ece_ppm`: the reliability of the first entry's probability in ten bins, and the expected calibration error over them.
//  - Two sets of slots: `brought` (the four the real player brought: the Pokemon the sheet matters for) and `all` six the block lists.
//  - The ability of an evolved Mega is not judged: the shown one is the Mega forme's, not the set's.
import { type AssumedSetContext, buildAssumedSet, createSheetBuilder, type Engine, revealedOnlySheet, type PokemonSet, sheetForChannel, type SheetSetup } from "@areneon/showdown-bridge";
import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import { toId } from "../../public-state/src/index.ts";
import { datasetPoolDetail } from "./loop-pool.ts";
import { type OracleGame, type Seat, truthPoints } from "./prediction-quality.ts";

export const POINTS = ["preview", "turn-1", "turn-3", "turn-5"] as const;
export type SheetPoint = (typeof POINTS)[number];
export const SHEET_FIELDS = ["item", "ability", "nature", "moves"] as const;
export type SheetField = (typeof SHEET_FIELDS)[number];
export const SOURCES = ["belief", "prior", "revealed-only", "rule"] as const;
export type SheetSourceName = (typeof SOURCES)[number];
export const SLOT_SETS = ["brought", "all"] as const;
export type SlotSet = (typeof SLOT_SETS)[number];
/** The largest `k` measured, and the cap of a chosen one. */
export const MAX_K = 8;
/** The coverage the smallest `k` must reach. */
export const COVERAGE_PPM = 950_000;
/** A `k` that cuts nothing: no field of a slot has this many entries. */
export const UNCUT = { item: 4096, ability: 4096, nature: 4096, moves: 4096 } as const;

const FULL = 1_000_000;
const BINS = 10;

export interface QualitySetup {
  readonly engine: Engine;
  /** The closed-regime sheet setup, whose port cuts nothing (`UNCUT`). */
  readonly sheet: SheetSetup;
  /** The scripted baseline's fixed rule. */
  readonly rule: AssumedSetContext;
}

/** The dev split's teams of a dataset, in the loop's own form and order (`datasetTeamPool` draws from dev and training together). */
export function devPool(engine: Engine, named: Parameters<typeof datasetPoolDetail>[1]): ReturnType<typeof datasetPoolDetail>["pool"] {
  const { pool, records } = datasetPoolDetail(engine, named);
  const dev = pool.hashes.flatMap((hash, i) => (records.get(hash)?.origin.split === "dev" ? [i] : []));
  return { teams: dev.map((i) => pool.teams[i] as PokemonSet[]), hashes: dev.map((i) => pool.hashes[i] as string), known_synthetic: pool.known_synthetic };
}

interface Entry {
  readonly id: string | null;
  readonly ppm: number;
}

export interface Bin {
  n: number;
  p_ppm: number;
  true: number;
}

interface Cell {
  n: number;
  hit_ppm: number;
  values: number;
  loss_n: number;
  loss_micro: number;
  covered: number[];
  bins: Bin[];
}

const emptyCell = (): Cell => ({ n: 0, hit_ppm: 0, values: 0, loss_n: 0, loss_micro: 0, covered: Array.from({ length: MAX_K }, () => 0), bins: Array.from({ length: BINS }, () => ({ n: 0, p_ppm: 0, true: 0 })) });

/** Judge one field's entries (in the block's order) against its true values: one for an id field, the set's moves for `moves`. */
export function judgeField(cell: Cell, entries: readonly Entry[], truth: readonly (string | null)[]): void {
  cell.n += 1;
  cell.values += truth.length;
  const best = entries[0]?.ppm ?? 0;
  const tied = entries.filter((e) => e.ppm === best);
  if (tied.length > 0) cell.hit_ppm += Math.floor((tied.filter((e) => truth.includes(e.id)).length * FULL) / tied.length);
  for (const value of truth) {
    const at = entries.findIndex((e) => e.id === value);
    if (at < 0) continue;
    cell.loss_n += 1;
    // An entry is rounded alone, so its ppm is never above the full share.
    cell.loss_micro += Math.round(-Math.log((entries[at] as Entry).ppm / FULL) * FULL) + 0;
    for (let k = at; k < MAX_K; k++) cell.covered[k] = (cell.covered[k] as number) + 1;
  }
  const first = entries[0];
  if (first === undefined) return;
  const bin = cell.bins[Math.min(BINS - 1, Math.floor((first.ppm * BINS) / FULL))] as Bin;
  bin.n += 1;
  bin.p_ppm += first.ppm;
  if (truth.includes(first.id)) bin.true += 1;
}

export interface SheetQuality {
  games: number;
  /** Points judged, by point (two seats a game; fewer where a game had ended). */
  points: Record<SheetPoint, number>;
  /** Points whose belief was refused, by code: left out of every row. */
  refusals: Record<string, number>;
  /** Points whose preview does not match the real team one to one. */
  no_truth: number;
  /** Pokemon the fixed rule built no set for: left out of its rows. */
  rule_failures: number;
  cells: Map<string, Cell>;
}

export const sheetQuality = (): SheetQuality => ({ games: 0, points: { preview: 0, "turn-1": 0, "turn-3": 0, "turn-5": 0 }, refusals: {}, no_truth: 0, rule_failures: 0, cells: new Map() });

type Slot = OpponentSheet["slots"][number];
const idEntries = (field: Slot["item"] | Slot["ability"] | Slot["nature"]): Entry[] => field.entries.map(({ id, ppm }) => ({ id, ppm }));
const certain = (value: string | null): Entry[] => [{ id: value, ppm: FULL }];
const itemOf = (name: string): string | null => (name === "" ? null : toId(name));

/** Score every point of both seats of one closed game. `on_block` is told the milliseconds each belief block took. */
export function scoreSheets(setup: QualitySetup, game: OracleGame, out: SheetQuality, on_block: (point: SheetPoint, ms: number) => void = () => undefined): void {
  out.games += 1;
  const formatId = setup.rule.config.format_id;
  const preview = new Map<Seat, OpponentSheet>();
  const turns = new Map<Seat, number>();
  for (const p of truthPoints(setup.engine, formatId, game)) {
    const lines = game.channels[p.seat].slice(0, p.index + 1);
    const request = JSON.parse((lines[p.index] as string).slice("|request|".length)) as { active?: unknown } | null;
    if (request?.active !== undefined) turns.set(p.seat, (turns.get(p.seat) ?? 0) + 1);
    const point = p.request === 0 ? "preview" : request?.active === undefined ? undefined : POINTS.find((name) => name === `turn-${turns.get(p.seat)}`);
    if (point === undefined) continue;
    if (p.truth === null) {
      out.no_truth += 1;
      continue;
    }
    const began = performance.now();
    const block = sheetForChannel(createSheetBuilder(setup.sheet, "closed"), { player: p.seat, lines, team: game.teams[p.seat] });
    on_block(point, performance.now() - began);
    if (point === "preview") preview.set(p.seat, block);
    const base = preview.get(p.seat);
    const code = block.source.refusal ?? base?.source.refusal;
    if (code !== undefined || base === undefined) {
      const key = code ?? "preview_not_judged";
      out.refusals[key] = (out.refusals[key] ?? 0) + 1;
      continue;
    }
    out.points[point] += 1;
    const blocks = { belief: block, prior: base, "revealed-only": revealedOnlySheet(p.state.opponent, p.flags) };
    for (const [i, mon] of p.state.opponent.roster.entries()) {
      const set = p.truth.team[i] as PokemonSet;
      const truth: Record<SheetField, (string | null)[]> = { item: [itemOf(set.item)], ability: [toId(set.ability)], nature: [toId(set.nature)], moves: set.moves.map(toId) };
      const given: [SheetSourceName, SheetField, Entry[]][] = [];
      for (const [name, source] of Object.entries(blocks) as [keyof typeof blocks, OpponentSheet][]) {
        const slot = source.slots[i] as Slot;
        given.push([name, "item", idEntries(slot.item)], [name, "ability", idEntries(slot.ability)], [name, "nature", idEntries(slot.nature)], [name, "moves", slot.moves.entries.map(({ id, inclusion_ppm }) => ({ id, ppm: inclusion_ppm }))]);
      }
      try {
        const assumed = buildAssumedSet(setup.rule, mon).set;
        given.push(["rule", "item", certain(itemOf(assumed.item))], ["rule", "ability", certain(toId(assumed.ability))], ["rule", "nature", certain(toId(assumed.nature))]);
      } catch {
        out.rule_failures += 1;
      }
      for (const slots of p.truth.brought.has(i) ? SLOT_SETS : (["all"] as const)) {
        for (const [source, field, entries] of given) {
          if (field === "ability" && mon.mega) continue;
          const key = `${slots}/${point}/${field}/${source}`;
          const cell = out.cells.get(key) ?? emptyCell();
          out.cells.set(key, cell);
          judgeField(cell, entries, truth[field]);
        }
      }
    }
  }
}

// ---- the report: counts and integer ppm only ----

const share = (num: number, den: number): number => (den === 0 ? 0 : Math.floor((num * FULL) / den));

export interface SheetRow {
  readonly slots: SlotSet;
  readonly point: SheetPoint;
  readonly field: SheetField;
  readonly source: SheetSourceName;
  readonly n: number;
  readonly top1_ppm: number;
  readonly log_loss_micro: number | null;
  /** True values with no entry; null for the fixed rule, which gives no distribution. */
  readonly no_mass: number | null;
  /** The share of true values among the first `k` entries, for k from 1 to 8. */
  readonly coverage_ppm: readonly number[];
  /** Null for the fixed rule. */
  readonly ece_ppm: number | null;
  readonly bins: readonly Bin[] | null;
}

/** The smallest `k` whose belief coverage reaches `COVERAGE_PPM` at every point measured, on the brought slots; `k` is the cap and `reached` false when none does. */
export interface ChosenK {
  readonly k: number;
  readonly reached: boolean;
}

export interface SheetQualityReport {
  readonly games: number;
  readonly points: Record<SheetPoint, number>;
  readonly refusals: Record<string, number>;
  readonly no_truth: number;
  readonly rule_failures: number;
  readonly chosen_k: Record<SheetField, ChosenK>;
  readonly rows: readonly SheetRow[];
}

function eceOf(bins: readonly Bin[]): number {
  const n = bins.reduce((sum, bin) => sum + bin.n, 0);
  return n === 0 ? 0 : Math.round(bins.reduce((sum, bin) => sum + Math.abs(bin.true * FULL - bin.p_ppm), 0) / n);
}

export function sheetQualityReport(found: SheetQuality): SheetQualityReport {
  const rows: SheetRow[] = [];
  for (const slots of SLOT_SETS) for (const point of POINTS) for (const field of SHEET_FIELDS) for (const source of SOURCES) {
    const cell = found.cells.get(`${slots}/${point}/${field}/${source}`);
    if (cell === undefined) continue;
    const rule = source === "rule";
    rows.push({
      slots, point, field, source,
      n: cell.n,
      top1_ppm: Math.floor(cell.hit_ppm / cell.n),
      log_loss_micro: rule || cell.loss_n === 0 ? null : Math.round(cell.loss_micro / cell.loss_n),
      no_mass: rule ? null : cell.values - cell.loss_n,
      coverage_ppm: cell.covered.map((count) => share(count, cell.values)),
      ece_ppm: rule ? null : eceOf(cell.bins),
      bins: rule ? null : cell.bins,
    });
  }
  const chosen = (field: SheetField): ChosenK => {
    const mine = rows.filter((row) => row.slots === "brought" && row.field === field && row.source === "belief");
    const k = Array.from({ length: MAX_K }, (_, i) => i + 1).find((at) => mine.length > 0 && mine.every((row) => (row.coverage_ppm[at - 1] as number) >= COVERAGE_PPM));
    return { k: k ?? MAX_K, reached: k !== undefined };
  };
  return {
    games: found.games,
    points: found.points,
    refusals: found.refusals,
    no_truth: found.no_truth,
    rule_failures: found.rule_failures,
    chosen_k: { item: chosen("item"), ability: chosen("ability"), nature: chosen("nature"), moves: chosen("moves") },
    rows,
  };
}
