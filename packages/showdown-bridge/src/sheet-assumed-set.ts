// The set of an opposing Pokemon in an open-sheet game, read from the sheet the engine sent this player (`probe-damage-sheet/1`).
//
// The only source is the opponent's sheet the shared reader read out of the player's OWN channel (`PublicSide.sheet`), so a closed-sheet
// game has nothing to build one from: its channel holds no sheet line, and one that did is refused before a builder sees it.
//
// What the battle has shown since beats the sheet: the item now held (or lost), a form that exists only in battle, an ability the species can
// have. What the sheet does not show, the Stat Points and IVs, follows the reviewed record, as in `damage-aware-assumed-set.ts`. The pinned validator judges
// the set. A set that cannot be built is an `AssumedSetError`; the caller makes that Pokemon's rows `unsupported` and never assumes another set.
import type { PublicMon, PublicSheetMon } from "@areneon/public-state";
import { type AssumedSet, type AssumedSetContext, AssumedSetError } from "./damage-aware-assumed-set.ts";
import { defaultIvs, type PokemonSet, type StatTable } from "./engine.ts";
import { exportPaste, importPaste } from "./teams.ts";
import type { TeamVocabulary } from "./team-vocabulary.ts";

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
type RosterEntry = TeamVocabulary["roster"][number];
/** What the engine says of a form: its base species, and what it is a battle form of. */
type BattleForm = { baseSpecies: string; battleOnly?: string | string[] };

/** Why a Pokemon has no set of its sheet. */
export type NoSetCause = "transformed" | "no_sheet_entry" | "no_legal_set" | "status_blocked";

/**
 * The roster entry the set is of. A form that exists only in battle (the engine's `battleOnly`: a stance, a hero form) and is shown is the
 * Pokemon's now, whichever field the reader shows it in; otherwise the team as built says it, that is the sheet, also where the battle shows a
 * species that hides a form. A form the roster does not list falls back to the base species.
 */
function entryOf(vocabulary: TeamVocabulary, species: (id: string) => BattleForm, mon: PublicMon, sheet: PublicSheetMon): RosterEntry {
  const listed = (id: string): RosterEntry | undefined => vocabulary.roster.find((entry) => entry.id === id);
  const battleForm = [mon.temp_species, mon.species].find((id) => id !== null && species(id).battleOnly !== undefined && toId(species(id).baseSpecies) === mon.base_species) ?? null;
  // A Mega Evolved Pokemon is declared as its base species holding the stone; the probe query sets `mega`.
  const entry = (mon.mega ? undefined : listed(battleForm ?? sheet.species)) ?? listed(mon.base_species);
  if (entry === undefined) throw new AssumedSetError("the sheet's species is not in the team vocabulary's roster");
  return entry;
}

export function buildSheetSet(context: AssumedSetContext, mon: PublicMon, sheet: PublicSheetMon): AssumedSet {
  const { engine, vocabulary, config } = context;
  if (mon.own) throw new AssumedSetError("a sheet set is for an opponent's Pokemon");
  if (mon.hp_num !== null && !mon.fainted && mon.hp_den !== 100) throw new AssumedSetError("an opponent's hit points are shown out of 100");
  const rule = config.assumed_set;
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(config.format_id).mod);
  const entry = entryOf(vocabulary, (id) => dex.species.get(id) as unknown as BattleForm, mon, sheet);
  const item = mon.mega ? (mon.mega_stone ?? "") : mon.item_known ? (mon.item ?? "") : (sheet.item ?? "");
  // An ability the battle gave it that its species cannot have is no part of a legal set: the one it was built with stands in.
  const ability = mon.ability !== null && entry.abilities.includes(mon.ability) ? mon.ability : sheet.ability;
  const nature = vocabulary.natures.find((one) => one.id === (sheet.nature ?? rule.nature));
  if (nature === undefined) throw new AssumedSetError("the sheet's nature is not in the team vocabulary");
  const set: PokemonSet = {
    name: "",
    species: dex.species.get(entry.id).name,
    item: item === "" ? "" : dex.items.get(item).name,
    ability: dex.abilities.get(ability).name,
    moves: sheet.moves.map((move) => dex.moves.get(move).name),
    nature: nature.name,
    gender: mon.gender ?? sheet.gender ?? "",
    evs: { ...rule.stat_points } as StatTable,
    ivs: defaultIvs(),
    level: mon.level ?? sheet.level,
  };
  const problems = engine.sim.TeamValidator.get(config.format_id).validateSet(structuredClone(set), {}) ?? [];
  if (problems.length > 0) throw new AssumedSetError(`no legal set holds what the sheet and the battle show: ${problems.join("; ")}`);
  const paste = exportPaste(engine, [set]);
  const back = importPaste(engine, paste);
  if (back.length !== 1 || exportPaste(engine, back) !== paste) throw new AssumedSetError("the sheet's set is not in the engine's canonical paste form");
  return { set, paste, revealed_moves: [...sheet.moves], filler_moves: [], unplaceable_moves: [], shown_hp_percent: mon.fainted ? 0 : mon.hp_num, mega: mon.mega };
}

/** The set of the Pokemon's sheet entry, or why there is none. `build` replaces the rule in a test. */
export function sheetSetOf(context: AssumedSetContext, mon: PublicMon, entry: PublicSheetMon | undefined, build?: (mon: PublicMon) => AssumedSet): AssumedSet | NoSetCause {
  // Before anything reads its form: the form a transformed Pokemon shows is another's.
  if (mon.volatiles.includes("transform")) return "transformed";
  if (entry === undefined) return "no_sheet_entry";
  try {
    return build === undefined ? buildSheetSet(context, mon, entry) : build(mon);
  } catch (error) {
    if (error instanceof AssumedSetError) return "no_legal_set";
    throw error;
  }
}
