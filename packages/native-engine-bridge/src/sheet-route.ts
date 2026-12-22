// The engine entities an `opponent_sheet` game can ask the native engine about (the twin of the native rows'
// `RowEncoder::unadmitted`, held equal to it through `fixtures/native-loop/sheet-route.json`).
//
// The blocks of a seat's rows are built from its own team (the trapping check's scenarios) and from every forme the opponent's species
// can show under the belief's prior and vocabulary: each forme's species, its abilities, the item it requires and the first move of its
// pool. A game is native only if the routing ledger admits all of them as well as the game's own entities.
import type { PokemonSet, TeamVocabulary, UsagePrior } from "@areneon/showdown-bridge";

/** The data the entities are read from: the belief's prior (species to formes) and the team vocabulary (formes to abilities, moves, required item). */
export interface SheetRouteData {
  prior: Pick<UsagePrior, "species">;
  vocabulary: Pick<TeamVocabulary, "roster">;
}

export class SheetRouteError extends Error {
  override name = "SheetRouteError";
}

const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");

const speciesOf = (set: PokemonSet): string => {
  const id = toId(set.species !== "" ? set.species : set.name);
  if (id === "") throw new SheetRouteError("a set names no species");
  return id;
};

/** The entities of one set as built: its species, ability, item and moves (the own side of the trapping scenario). */
export function setEntities(set: PokemonSet): string[] {
  const found = new Set<string>([`species:${speciesOf(set)}`]);
  for (const [kind, name] of [["ability", set.ability], ["item", set.item]] as const) if (toId(name) !== "") found.add(`${kind}:${toId(name)}`);
  for (const move of set.moves) found.add(`move:${toId(move)}`);
  return [...found];
}

/** The entities every forme of the opponent set's species can show. Throws `SheetRouteError` for a species the belief's data does not know. */
export function foeEntities(set: PokemonSet, data: SheetRouteData): string[] {
  const unknown = (): never => {
    throw new SheetRouteError("a species of the opponent's team is not in the belief's data");
  };
  const species = speciesOf(set);
  const formes = data.prior.species.find((s) => s.id === species)?.formes.map((f) => f.id) ?? [species];
  const found = new Set<string>();
  for (const id of formes) {
    const entry = data.vocabulary.roster.find((r) => r.id === id) ?? unknown();
    for (const ability of entry.abilities) {
      found.add(`species:${entry.id}`);
      found.add(`ability:${ability}`);
      if (entry.required_item !== undefined) found.add(`item:${entry.required_item}`);
    }
    if (entry.abilities.length === 0) found.add(`species:${entry.id}`);
    const first = entry.moves[0];
    if (first !== undefined) found.add(`move:${toId(first)}`);
  }
  return [...found];
}

/** What a seat's blocks can ask about in a game of `own` against `foe`: sorted and unique. */
export function sheetEntities(own: readonly PokemonSet[], foe: readonly PokemonSet[], data: SheetRouteData): string[] {
  const found = new Set<string>();
  for (const set of own) for (const id of setEntities(set)) found.add(id);
  for (const set of foe) for (const id of foeEntities(set, data)) found.add(id);
  return [...found].sort();
}
