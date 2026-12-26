// The reference of the native closed-regime belief (the loop crate, src/belief/{slot,solve}.rs): the TypeScript `belief` of
// `@areneon/opponent-model` over the committed usage prior and team vocabulary with seeded opponent previews and evidence,
// as the Rust test reads it. Each case holds the per-slot evidence (what `slotEvidence` reads of the reader's Pokemon), the
// config's floor and hiding abilities, and either the marginals of every slot as exact `num/den` text, a refusal code, or
// the mark of a disguise mixture. `sheet_cases` are the same with the opponent's engine-sent team sheet as hard evidence (the
// open regime): each case also lists the sheet entry of every slot.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-ref.ts [--check]
//   writes fixtures/native-loop/belief-cases.json, or with --check fails when the committed file is not what this run gives.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type PublicMon, type PublicSheetMon, type PublicSide, shownSpecies } from "@areneon/public-state";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";
import { closedSheetFiles } from "../src/closed-sheet-prior.ts";
import { BeliefError } from "../../opponent-model/src/error.ts";
import { belief, hiddenSpecies } from "../../opponent-model/src/belief.ts";
import { digest } from "../../opponent-model/src/canonical.ts";
import { SET_FACTS, slotEvidence } from "../../opponent-model/src/evidence.ts";
import { SHEET_K, opponentSheet, refusedSheet, sheetRefusalOf } from "../../opponent-model/src/sheet.ts";
import type { Ratio } from "../../opponent-model/src/ratio.ts";
import type { DisguiseAssignment, Marginal, SlotBelief } from "../../opponent-model/src/types.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/belief-cases.json");
const active = JSON.parse(readFileSync(join(root, "config/regulation/active.json"), "utf8")) as { format_id: string };
const FORMAT = active.format_id;
const vocabularyFile = JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.json"), "utf8")) as TeamVocabulary;
const vocabularyHash = (JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.summary.json"), "utf8")) as { vocabulary_hash: string }).vocabulary_hash;
const vocabulary = { ...vocabularyFile, vocabulary_hash: vocabularyHash, shown_species: shownSpecies(FORMAT) };
const PRIOR_NAME = basename(closedSheetFiles(root, FORMAT).generator_prior_file);
export const PRIOR = PRIOR_NAME;
const prior = JSON.parse(readFileSync(join(root, "config/opponent-model", FORMAT, PRIOR_NAME), "utf8")) as UsagePrior;

let state = 0x5eed1234abcdef01n;
const next = (): number => {
  state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
  return Number(state >> 33n);
};
const below = (n: number): number => next() % n;
const chance = (percent: number): boolean => below(100) < percent;
const pick = <T>(list: readonly T[]): T => list[below(list.length)] as T;
const show = (r: Ratio): string => `${r.num}/${r.den}`;
const list = <T extends string | null>(m: readonly Marginal<T>[]): [T, string][] => m.map((x) => [x.id, show(x.p)]);

const roster = new Map(vocabulary.roster.map((r) => [r.id, r]));
const usable = prior.species.filter((s) => roster.has(s.id) && s.formes.every((f) => roster.has(f.id)));
const HIDING = ["illusion"];
/** The block's `source.hash` in these cases: any fixed hash (the real one comes from the run's configuration). */
const BLOCK_HASH = "c".repeat(64);

interface Evidence {
  base_species: string;
  species: string | null;
  evidence: ReturnType<typeof slotEvidence>;
}

function mon(entry: Evidence): PublicMon {
  const e = entry.evidence;
  return {
    own: false,
    name: null,
    base_species: entry.base_species,
    species: entry.species,
    temp_species: null,
    level: e.level,
    gender: e.gender,
    shiny: false,
    hp_num: 100,
    hp_den: 100,
    status: null,
    fainted: false,
    brought: e.settled ? true : null,
    active_slot: null,
    boosts: {},
    volatiles: e.transformed ? ["transform"] : [],
    moves_revealed: [...e.moves],
    item: e.item,
    item_known: e.item !== null,
    item_lost: false,
    item_received: false,
    ability: e.ability,
    ability_received: false,
    ability_suppressed: false,
    mega: e.mega,
    mega_stone: e.megaStone,
    can_mega_evo: false,
    phantom: false,
  } as unknown as PublicMon;
}

function sample(): Evidence[] {
  const chosen = new Set<number>();
  const forced = usable.findIndex((s) => hidesOf(s));
  if (forced >= 0 && chance(40)) chosen.add(forced);
  while (chosen.size < 6) chosen.add(below(usable.length));
  let settledLeft = below(5);
  return [...chosen].map((at): Evidence => {
    const species = usable[at] as (typeof usable)[number];
    const settled = settledLeft > 0 && chance(55);
    if (!settled) {
      return { base_species: species.id, species: species.id, evidence: { name: null, shown: species.id, level: 50, gender: null, settled: false, item: null, ability: null, moves: [], transformed: false, mega: false, megaStone: null } };
    }
    settledLeft -= 1;
    const forme = pick(species.formes);
    const entry = roster.get(forme.id) as NonNullable<ReturnType<typeof roster.get>>;
    const isMega = entry.required_item !== undefined && forme.id !== species.id;
    const mega = isMega && chance(60);
    const shown = mega || !isMega ? forme.id : species.id;
    const pool = entry.moves;
    const moves = [...new Set(Array.from({ length: below(4) }, () => pick(pool)))];
    if (chance(8)) moves.push("struggle");
    const item = chance(30) ? (chance(60) && forme.items.entries.length > 0 ? pick(forme.items.entries).id : pick(vocabulary.items)) : null;
    const ability = chance(35) ? (chance(85) ? pick(entry.abilities) : pick(roster.get(species.id)?.abilities ?? entry.abilities)) : null;
    return {
      base_species: species.id,
      species: shown,
      evidence: { name: null, shown, level: 50, gender: null, settled: true, item, ability, moves, transformed: false, mega, megaStone: mega ? (chance(20) ? pick(vocabulary.items) : (entry.required_item ?? null)) : null },
    };
  });
}

const hidesOf = (species: (typeof usable)[number]): boolean => [species.id, ...species.formes.map((f) => f.id)].some((id) => roster.get(id)?.abilities.some((a) => HIDING.includes(a)));

/** The evidence of a slot the sheet describes: what the Pokemon shows is mostly what it was built with, sometimes not. */
function sheeted(): { mons: Evidence[]; sheets: PublicSheetMon[] } {
  const chosen = new Set<number>();
  const forced = usable.findIndex((s) => hidesOf(s));
  if (forced >= 0 && chance(40)) chosen.add(forced);
  while (chosen.size < 6) chosen.add(below(usable.length));
  let settledLeft = below(5);
  const mons: Evidence[] = [];
  const sheets: PublicSheetMon[] = [];
  for (const at of chosen) {
    const species = usable[at] as (typeof usable)[number];
    const forme = pick(species.formes);
    const entry = roster.get(forme.id) as NonNullable<ReturnType<typeof roster.get>>;
    const isMega = entry.required_item !== undefined && forme.id !== species.id;
    // A stone holder is built as the Mega forme and shown as the species until it evolves.
    const holder = isMega && chance(80);
    const built = holder ? species.id : isMega ? species.id : forme.id;
    const item = holder ? (entry.required_item as string) : chance(85) ? (chance(60) && forme.items.entries.length > 0 ? pick(forme.items.entries).id : pick(vocabulary.items)) : null;
    const pool = (holder ? entry : (roster.get(built) as NonNullable<ReturnType<typeof roster.get>>)).moves;
    const moves = [...new Set(Array.from({ length: 1 + below(4) }, () => pick(pool)))];
    if (chance(4)) moves[0] = pick(vocabulary.roster).moves[0] as string;
    const nature = chance(92) ? (chance(3) ? "notanature" : pick(vocabulary.natures ?? []).id) : null;
    const ability = pick((holder ? (roster.get(species.id) as NonNullable<ReturnType<typeof roster.get>>) : entry).abilities);
    const sheet: PublicSheetMon = { species: built, item, ability, moves, nature, gender: pick([null, "M", "F"]), level: chance(4) ? 100 : 50 };
    sheets.push(sheet);
    const settled = settledLeft > 0 && chance(55);
    if (!settled) {
      mons.push({ base_species: species.id, species: species.id, evidence: { name: null, shown: species.id, level: null, gender: null, settled: false, item: null, ability: null, moves: [], transformed: false, mega: false, megaStone: null } });
      continue;
    }
    settledLeft -= 1;
    const mega = holder && chance(50);
    const shown = mega ? forme.id : built;
    const showsAbility = chance(45);
    mons.push({
      base_species: species.id,
      species: shown,
      evidence: {
        name: null,
        shown,
        level: chance(90) ? sheet.level : 50,
        gender: sheet.gender !== null && chance(90) ? sheet.gender : null,
        settled: true,
        item: chance(25) ? (chance(90) ? sheet.item : pick(vocabulary.items)) : null,
        ability: showsAbility ? (chance(85) ? ability : pick(roster.get(species.id)?.abilities ?? entry.abilities)) : null,
        moves: moves.filter(() => chance(60)),
        transformed: false,
        mega,
        megaStone: mega ? (chance(90) ? (entry.required_item ?? null) : pick(vocabulary.items)) : null,
      },
    });
  }
  return { mons, sheets };
}

function caseOf(mons: Evidence[], sheets: readonly PublicSheetMon[] | null, fixed?: { floor: number; hiding: string[] }): unknown {
  const floor = fixed === undefined ? pick([0, 0, 10]) : fixed.floor;
  const hiding = fixed === undefined ? (chance(50) ? HIDING : []) : fixed.hiding;
  const config = { schema_version: 1, identity_hiding_abilities: hiding, max_legality_redraws: 32, max_disguise_assignments: 64, ...(floor === 0 ? {} : { support_floor_ppm: floor }) };
  const publicMons = mons.map(mon);
  const evidence = publicMons.map((m) => slotEvidence(m));
  const hides = mons.map((m, i) => (hiding.length > 0 ? (sheets === null ? hidesOf(prior.species.find((s) => s.id === m.base_species) as (typeof usable)[number]) : hiding.includes((sheets[i] as PublicSheetMon).ability)) : false));
  const mixed = hides.some((h, i) => h && !(evidence[i] as { settled: boolean }).settled) && evidence.some((e) => e.settled);
  const head = { floor, hiding, species: mons.map((m) => ({ base_species: m.base_species, species: m.species })), evidence, ...(sheets === null ? {} : { sheet: sheets }) };
  const opponent = { roster: publicMons, set_facts: SET_FACTS, ...(sheets === null ? {} : { sheet: sheets as PublicSheetMon[] }) } as unknown as PublicSide;
  try {
    const result = belief({ prior, vocabulary, config: config as never, opponent, flags: [] });
    const block = digest(opponentSheet(result, opponent, BLOCK_HASH, SHEET_K));
    const slotOf = (s: SlotBelief): unknown => {
      // The whole slot as one array (a fixed order), digested: the marginals' exact ratios are long.
      const whole = [s.species, s.settled, show(s.p_brought), s.formes.map((f) => [f.id, f.mega, show(f.p)]), list(s.abilities), list(s.items), list(s.moves), list(s.spreads)];
      return { species: s.species, settled: s.settled, p_brought: show(s.p_brought), sha256: createHash("sha256").update(JSON.stringify(whole)).digest("hex") };
    };
    const only = result.assignments[0] as DisguiseAssignment;
    // A disguise mixture is the belief with more than the identity assignment (or a moved one): the native result lists the assignments.
    if (mixed) {
      return { ...head, block, assignments: result.assignments.map((a) => ({ moved: a.moved.map((m) => [m.position, m.slot]), weight: a.weight.toString(), p: show(a.p), normaliser: a.normaliser.toString(), required: [...a.required], slots: a.slots.map(slotOf) })) };
    }
    return { ...head, block, slots: only.slots.map(slotOf) };
  } catch (e) {
    if (!(e instanceof BeliefError)) throw e;
    const refused = sheetRefusalOf(e) === null ? null : digest(refusedSheet(opponent, sheetRefusalOf(e) as never, BLOCK_HASH));
    return { ...head, block: refused, error: e.code };
  }
}

/**
 * The hidden-forme cases, after the seeded ones so those keep their draws: for every prior species the engine announces as
 * another prior species, a preview slot shown as that species unseen, in play with no reveal, and in play with the hidden forme's
 * first ability, beside five other species of the seeded draw. No species is named: the pairs come from the engine's table.
 */
function hiddenCases(): unknown[] {
  const out: unknown[] = [];
  for (const [shownId, hidden] of hiddenSpecies(prior, vocabulary.shown_species)) {
    const shown = usable.find((s) => s.id === shownId);
    if (shown === undefined) continue;
    for (const h of hidden) {
      const ability = roster.get(h.id)?.abilities[0] ?? null;
      let others: Evidence[] = [];
      while (others.length < 5) others = sample().filter((m) => m.base_species !== shownId && !hidden.some((x) => x.id === m.base_species)).slice(0, 5);
      const at = (settled: boolean, revealed: string | null): Evidence => ({
        base_species: shownId,
        species: shownId,
        evidence: { name: null, shown: shownId, level: 50, gender: null, settled, item: null, ability: revealed, moves: [], transformed: false, mega: false, megaStone: null },
      });
      for (const slot of [at(false, null), at(true, null), at(true, ability)]) out.push(caseOf([slot, ...others], null, { floor: 0, hiding: [] }));
    }
  }
  return out;
}

export function build(): unknown {
  const closed = Array.from({ length: 100 }, () => caseOf(sample(), null));
  const cases = [...closed, ...hiddenCases()];
  // After the closed cases, so their draws (and bytes) are what they were.
  const sheet_cases = Array.from({ length: 150 }, () => {
    const { mons, sheets } = sheeted();
    return caseOf(mons, sheets);
  });
  return { prior: PRIOR_NAME, cases, sheet_cases };
}

const text = `${JSON.stringify(build())}\n`;
if (process.argv.includes("--check")) {
  if (readFileSync(OUT, "utf8") !== text) {
    process.stderr.write("fixtures/native-loop/belief-cases.json is not what the belief gives: regenerate it\n");
    process.exit(1);
  }
} else {
  writeFileSync(OUT, text);
}
