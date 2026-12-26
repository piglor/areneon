// The reference of the belief over seeded random evidence, first made with the belief as it was before it was made faster (the commit
// in `BASE`): `belief` and `opponentSheet` of `@areneon/opponent-model` must keep giving these digests, and so must the native
// belief (the loop crate, `tests/belief_random.rs`). To make the file again from the old code, check out `BASE`, copy this script
// into it and run it there: it imports only what that commit has.
//
// A case starts from a team that could be real (formes, items under the Item Clause, abilities, moves), shows part of it the way
// a battle does (moves, abilities and items revealed, items used up, knocked off or received, Mega Evolutions, Transform, fainted
// and active Pokemon) and, one time in five, contradicts itself. Three groups: the live format with the prior its closed games read
// (few kinds of item: most items weigh the same to every slot), the format of a usage prior (every item weighs something else), and
// the live format with a prior of equal weights (exact ties). A new live regulation is new first and last groups: make the file again
// then, with the belief of that day. Each case holds the evidence as `slotEvidence` gives it, what the trapping constraint reads of
// every foe, the check's answers, and three SHA-256: `belief`, the exact ratios both languages have; `whole`, everything the
// TypeScript belief holds (its cells, modes and constraints too, which only the sampler and the diagnostics read and the native
// belief has not); and `block`.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-random-ref.ts [--check | --stats]
//   writes fixtures/native-loop/belief-random.json; --check fails when the committed file is not what this run gives.
// More states, to compare two versions of the belief: node .../native-belief-random-ref.ts --out FILE --draw N --times T
//   writes T times as many cases, of another draw N, to FILE; run it in both checkouts and compare the files.
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { type PublicMon, type PublicSheetMon, type PublicSide, shownSpecies } from "@areneon/public-state";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";
import * as model from "../../opponent-model/src/belief.ts";
import { digest } from "../../opponent-model/src/canonical.ts";
import { BeliefError } from "../../opponent-model/src/error.ts";
import { SET_FACTS, slotEvidence, trapEvidence } from "../../opponent-model/src/evidence.ts";
import { beliefDigest } from "../../opponent-model/src/identity.ts";
import type { Ratio } from "../../opponent-model/src/ratio.ts";
import { SHEET_K, opponentSheet, refusedSheet, sheetRefusalOf } from "../../opponent-model/src/sheet.ts";
import type { TrapCandidate, TrapLevel } from "../../opponent-model/src/trapping.ts";
import type { Marginal, SlotBelief } from "../../opponent-model/src/types.ts";
import { closedSheetFiles } from "../src/closed-sheet-prior.ts";

type Belief = typeof model.belief;
type Records = Pick<Parameters<Belief>[0], "prior" | "vocabulary" | "config">;
type Request = Omit<Parameters<Belief>[0], keyof Records>;
interface Solver {
  belief(request: Request): ReturnType<Belief>;
  values(request: Request): ReturnType<Belief>;
}
/**
 * One solver for all cases of a config, so each case meets what the cases before it left in the solver. The whole belief comes from one that
 * keeps next to nothing, the block from one that keeps everything. `BASE` has no solver: there both are `belief`.
 */
function solverOf(records: Records): Solver {
  const make = (model as { createBeliefSolver?: (records: Records, limit?: number) => Solver }).createBeliefSolver;
  if (make === undefined) return { belief: (request) => model.belief({ ...records, ...request }), values: (request) => model.belief({ ...records, ...request }) };
  const [few, all] = [make(records, 3), make(records)];
  return { belief: (request) => few.belief(request), values: (request) => all.values(request) };
}
const BASE = "e91bceaf";
const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/belief-random.json");
const BLOCK_HASH = "e".repeat(64);
const HIDING = ["illusion"];
/** The most kinds of item (columns of the Item Clause joint) a case with few kinds has. */
const FEW = 8;

const json = <T>(...path: string[]): T => JSON.parse(readFileSync(join(root, ...path), "utf8")) as T;
const { values: args } = parseArgs({ options: { check: { type: "boolean" }, stats: { type: "boolean" }, out: { type: "string" }, draw: { type: "string" }, times: { type: "string" } } });
const TIMES = Number(args.times ?? 1);
interface Group {
  readonly format: string;
  readonly prior: string;
  readonly cases: number;
  readonly seed: bigint;
  readonly ties?: boolean;
}
const { format_id: LIVE } = json<{ format_id: string }>("config/regulation/active.json");
/** The format a committed prior is of: the directory that holds it. */
const formatOf = (file: string): string => {
  const [format, ...more] = readdirSync(join(root, "config/opponent-model")).filter((dir) => existsSync(join(root, "config/opponent-model", dir, file)));
  if (format === undefined || more.length > 0) throw new Error(`one format has the prior ${file}`);
  return format;
};
const USAGE_PRIOR = "usage-prior.2026-09-1630.v2.27c735b6.json";
/** The live format's prior of equal weights: the role-set table filled without the training mix. */
const equalPrior = readdirSync(join(root, "config/opponent-model", LIVE)).filter((file) => file.startsWith("role-sets.fill-uniform-v1."));
if (equalPrior.length !== 1) throw new Error("the live format has one role-sets prior of equal weights");
const GROUPS: readonly Group[] = [
  { format: LIVE, prior: basename(closedSheetFiles(root, LIVE).generator_prior_file), cases: 380, seed: 0x5eed0001n },
  { format: formatOf(USAGE_PRIOR), prior: USAGE_PRIOR, cases: 80, seed: 0x5eed0002n },
  // Exact ties: no floor, and two formes of a slot are often equally likely.
  { format: LIVE, prior: equalPrior[0] as string, cases: 60, seed: 0x5eed0003n, ties: true },
];

type Species = UsagePrior["species"][number];
const show = (r: Ratio): string => `${r.num}/${r.den}`;
const list = <T extends string | null>(m: readonly Marginal<T>[]): [T, string][] => m.map((x) => [x.id, show(x.p)]);
const slotOf = (s: SlotBelief): unknown => [s.species, s.settled, show(s.p_brought), s.formes.map((f) => [f.id, f.mega, show(f.p)]), list(s.abilities), list(s.items), list(s.moves), list(s.spreads)];
const sha = (value: unknown): string => createHash("sha256").update(JSON.stringify(value)).digest("hex");

function group({ format, prior: priorName, cases, seed, ties = false }: Group): { record: unknown; stats: Record<string, number> } {
  const record = json<TeamVocabulary>("fixtures/showdown", format, "team-vocabulary.json");
  const vocabulary = { ...record, vocabulary_hash: json<{ vocabulary_hash: string }>("fixtures/showdown", format, "team-vocabulary.summary.json").vocabulary_hash, shown_species: shownSpecies(format) };
  const prior = json<UsagePrior>("config/opponent-model", format, priorName);
  const stats: Record<string, number> = {};
  const count = (key: string): void => void (stats[key] = (stats[key] ?? 0) + 1);

  let state: bigint = seed + (BigInt(args.draw ?? 0) << 32n);
  const below = (n: number): number => {
    state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
    return Number(state >> 33n) % n;
  };
  const chance = (percent: number): boolean => below(100) < percent;
  const pick = <T>(from: readonly T[]): T => from[below(from.length)] as T;

  type Entry = (typeof vocabulary.roster)[number];
  const roster = new Map<string, Entry>(vocabulary.roster.map((r) => [r.id, r]));
  const entryOf = (id: string): Entry => roster.get(id) as Entry;
  const usable = prior.species.filter((s) => roster.has(s.id) && s.formes.every((f) => roster.has(f.id)));
  const stones = new Set(vocabulary.roster.flatMap((r) => (r.required_item === undefined ? [] : [r.required_item])));
  const plainItems = vocabulary.items.filter((i) => !stones.has(i));
  const hiders = usable.filter((s) => s.formes.some((f) => entryOf(f.id).abilities.some((a) => HIDING.includes(a))));

  const mon = (species: Species): PublicMon => ({
    own: false, name: null, base_species: species.id, species: species.id, temp_species: null, level: 50, gender: null, shiny: false,
    hp_num: 100, hp_den: 100, status: null, fainted: false, brought: null, active_slot: null, boosts: {}, volatiles: [], moves_revealed: [],
    item: null, item_known: false, item_lost: false, item_received: false, ability: null, ability_received: false, ability_suppressed: false,
    mega: false, mega_stone: null, stats: null, moves_own: null, pp: {}, can_mega_evo: false,
  });

  /** One team as built, and what the battle has shown of it. */
  function sample(): { mons: PublicMon[]; sheet: PublicSheetMon[] | null } {
    const chosen = new Set<Species>();
    if (hiders.length > 0 && chance(12)) chosen.add(pick(hiders));
    while (chosen.size < 6) chosen.add(pick(usable));
    const six = [...chosen];
    const held = new Set<string>();
    const everyone = chance(10);
    let shown = everyone ? 4 : below(5);
    let onField = 0;
    const mons: PublicMon[] = [];
    const sheet: PublicSheetMon[] = [];
    six.forEach((species, at) => {
      const forme = pick(species.formes);
      const entry = entryOf(forme.id);
      const holder = entry.required_item !== undefined && forme.id !== species.id;
      const listed = forme.items.entries.map((e) => e.id).filter((i) => !stones.has(i) && !held.has(i));
      const item = entry.required_item ?? (chance(80) && listed.length > 0 ? pick(listed) : pick(plainItems.filter((i) => !held.has(i))));
      held.add(item);
      const base = holder ? entryOf(species.id) : entry;
      const ability = pick(base.abilities);
      const moves = [...new Set(Array.from({ length: 4 }, () => pick(entry.moves)))];
      sheet.push({ species: holder ? species.id : forme.id, item, ability, moves, nature: pick(vocabulary.natures).id, gender: null, level: 50 });
      const m = mon(species);
      mons.push(m);
      const seen = shown > 0 && (6 - at <= shown || chance(60));
      if (!seen && !everyone) return;
      if (seen) {
        shown -= 1;
        m.brought = true;
        if (onField < 2 && chance(55)) m.active_slot = "ab"[onField++] as string;
        else m.fainted = chance(30);
      }
      if (!holder) m.species = forme.id;
      m.moves_revealed = moves.slice(0, below(5));
      if (chance(6)) m.moves_revealed.push("struggle");
      if (holder && chance(60)) Object.assign(m, { mega: true, mega_stone: item, species: forme.id });
      if (chance(35)) {
        m.ability = m.mega ? pick(entry.abilities) : ability;
        count("ability shown");
      }
      const story = below(100);
      if (story < 25) [m.item, m.item_known] = [item, true];
      else if (story < 35) Object.assign(m, { item_known: true, item_lost: true });
      else if (story < 42) Object.assign(m, { item: pick(vocabulary.items), item_known: true, item_lost: true, item_received: true });
      if (story < 42) count(story < 25 ? "item shown" : story < 35 ? "item used up or knocked off" : "item received");
      if (chance(4)) [m.ability, m.ability_received] = [pick(vocabulary.roster).abilities[0], true];
      if (chance(4)) m.ability_suppressed = true;
      if (chance(3)) m.volatiles = ["transform"];
    });
    if (everyone) count("all six show something");
    return { mons, sheet: chance(30) ? sheet : null };
  }

  /**
   * A Pokemon shown as a species with a hidden forme (its formes come from two prior entries, so not in the order of their ids) among
   * five that each show their Mega stone: nothing the others hold tells its formes apart, so equal weights stay exactly equal. A few
   * of the five may also have evolved, or show a move or nothing.
   */
  function tied(): { mons: PublicMon[]; sheet: null } {
    const shownAs = pick([...model.hiddenSpecies(prior, vocabulary.shown_species).keys()].filter((id) => roster.has(id)));
    const megas = usable.flatMap((s) => (s.id === shownAs ? [] : s.formes.filter((f) => f.id !== s.id && entryOf(f.id).required_item !== undefined).slice(0, 1).map((f) => ({ s, f }))));
    const five = new Set<(typeof megas)[number]>();
    while (five.size < 5) five.add(pick(megas));
    const mons = [...five].map(({ s, f }, at): PublicMon => {
      const stone = entryOf(f.id).required_item as string;
      const m = { ...mon(s), brought: at < 4 ? true : null };
      if (chance(15)) return m;
      Object.assign(m, chance(30) ? { mega: true, mega_stone: stone, species: f.id } : { item: stone, item_known: true });
      if (chance(20)) m.moves_revealed = [pick(entryOf(f.id).moves)];
      return m;
    });
    mons.splice(below(6), 0, { ...mon(usable[0] as Species), base_species: shownAs, species: shownAs });
    return { mons, sheet: null };
  }

  /** Something a real battle between legal teams would not show. */
  function contradict(mons: PublicMon[], sheet: PublicSheetMon[] | null): void {
    count("contradiction tried");
    const m = pick(mons);
    const other = pick(mons.filter((x) => x !== m));
    switch (below(sheet === null ? 7 : 10)) {
      case 0: {
        const twice = { item: pick(plainItems), item_known: true, item_received: false };
        Object.assign(m, twice);
        Object.assign(other, twice);
        return;
      }
      case 1: m.ability = pick(vocabulary.roster).abilities[0]; return;
      case 2: for (const x of mons) x.brought = true; return;
      case 3: Object.assign(m, { mega: true, mega_stone: pick(vocabulary.items) }); return;
      case 4: m.moves_revealed = [...new Set(Array.from({ length: 7 }, () => pick(entryOf(m.base_species).moves)))]; return;
      case 5: m.phantom = true; return;
      case 6: [m.base_species, m.species] = ["notaspecies", null]; return;
      case 7: pick(sheet as PublicSheetMon[]).item = pick(vocabulary.items); return;
      case 8: pick(sheet as PublicSheetMon[]).nature = "notanature"; return;
      default: pick(sheet as PublicSheetMon[]).level = 49;
    }
  }

  /** A check that answers from draws made on asking, mostly "nothing"; what it was asked is recorded. */
  function trapping(): { observed: TrapLevel[]; shows: Record<string, TrapLevel[]>; check: { observed: TrapLevel[]; shows(c: TrapCandidate): TrapLevel[] } } {
    const observed = Array.from({ length: 1 + below(2) }, (): TrapLevel => (chance(80) ? 0 : 1));
    const shows: Record<string, TrapLevel[]> = {};
    return {
      observed,
      shows,
      check: { observed, shows: (c) => (shows[`${c.species}|${c.ability}|${c.item ?? ""}`] ??= observed.map((): TrapLevel => (chance(75) ? 0 : chance(70) ? 1 : 2))) },
    };
  }

  const solvers = new Map([0, 10].map((floor) => [floor, solverOf({ prior, vocabulary, config: { schema_version: 1, identity_hiding_abilities: HIDING, max_legality_redraws: 32, max_disguise_assignments: 64, ...(floor === 0 ? {} : { support_floor_ppm: floor }) } })]));
  const out = Array.from({ length: cases * TIMES }, () => {
    const { mons, sheet } = ties ? tied() : sample();
    if (!ties && chance(20)) contradict(mons, sheet);
    const floor = ties || !chance(75) ? 0 : 10;
    const solver = solvers.get(floor) as Solver;
    const trap = !ties && chance(50) ? trapping() : null;
    const opponent = { roster: mons, set_facts: SET_FACTS, ...(sheet === null ? {} : { sheet }) } as unknown as PublicSide;
    const head = {
      floor,
      mons: mons.map((m) => {
        const e = slotEvidence(m);
        const t = trapEvidence(m, roster, true);
        return [m.base_species, m.species, m.phantom === true, [e.settled, e.item, e.ability, e.moves, e.transformed, e.mega, e.megaStone, e.level, e.gender], [t.active, t.species, t.eligible]];
      }),
      ...(sheet === null ? {} : { sheet: sheet.map((s) => [s.species, s.item, s.ability, s.moves, s.nature, s.gender, s.level]) }),
    };
    const asked = trap === null ? {} : { trap: { observed: trap.observed, shows: trap.shows } };
    count(sheet === null ? "closed" : "open");
    if (trap !== null) count("trapping check");
    try {
      const request = { opponent, flags: [], trapping: trap?.check ?? null };
      const found = solver.belief(request);
      const block = opponentSheet(solver.values(request), opponent, BLOCK_HASH, SHEET_K);
      const mixed = block.source.refusal !== undefined;
      count(mixed ? "disguise unsettled" : "a normal block");
      const first = found.assignments[0]?.slots ?? [];
      const even = (list: readonly { readonly p: Ratio }[]): boolean => list.some((a, i) => list.some((b, j) => i < j && a.p.num === b.p.num && a.p.den === b.p.den && list.every((c) => c.p.num * a.p.den <= a.p.num * c.p.den)));
      if (first.some((s) => even(s.formes))) count("two likeliest formes exactly equal");
      const items = new Set(first.flatMap((s) => s.cells.flatMap((c) => (c.item === null ? [] : [c.item]))));
      const kinds = new Set([...items].map((i) => first.map((s) => s.cells.filter((c) => c.item === i).reduce((sum, c) => sum + c.weight, 0n)).join())).size;
      count(kinds <= FEW ? "few kinds of item" : "many kinds of item");
      const whole = mixed ? found.assignments.map((a) => [a.moved.map((v) => [v.position, v.slot]), `${a.weight}`, show(a.p), `${a.normaliser}`, a.required, a.slots.map(slotOf)]) : first.map(slotOf);
      return { ...head, ...asked, ...(mixed ? { mixed } : {}), belief: sha(whole), whole: beliefDigest(found), block: digest(block) };
    } catch (e) {
      if (!(e instanceof BeliefError)) throw e;
      const code = sheetRefusalOf(e);
      if (code === null) throw e;
      count(`refused: ${code}`);
      return { ...head, ...asked, error: code, block: digest(refusedSheet(opponent, code, BLOCK_HASH)) };
    }
  });
  return { record: { format, prior: priorName, cases: out }, stats };
}

const groups = GROUPS.map(group);
const text = `${JSON.stringify({ base: BASE, block_hash: BLOCK_HASH, hiding: HIDING, groups: groups.map((g) => g.record) }).replaceAll('{"floor"', '\n{"floor"')}\n`;
if (args.stats === true) {
  process.stdout.write(`${JSON.stringify(groups.map((g) => g.stats), null, 1)}\n`);
} else if (args.check === true) {
  if (readFileSync(OUT, "utf8") !== text) {
    process.stderr.write("fixtures/native-loop/belief-random.json is not what the belief gives: the belief changed a value\n");
    process.exit(1);
  }
} else {
  if (args.out === undefined && (args.draw !== undefined || args.times !== undefined)) throw new Error("another draw is written to --out FILE, never over the committed file");
  writeFileSync(args.out ?? OUT, text);
}
