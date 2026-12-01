// What a Pokemon can turn into during a battle, as data the pinned engine gives (ADR-031 erratum E31-1, owner request): which held
// item makes which forme (Mega or other) of which species, which starting abilities change the forme in battle, each species's battle-only
// formes, what a move, ability or item sets by a literal and the abilities of every forme named. The routing entity set of a game (`routingEntities`) widens the starting teams'
// entities by it, so a game whose Mega Evolution reaches an entity the ledger has not admitted is not routed native. The table is
// exported from the engine's own item, ability and species data by the bridge (no name is written in code).
export interface FormTable {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  /** Item id to the forme it makes of each species id: a Mega stone's Mega forme (the engine's `megaStone`), a Primal orb's, a mask's or a crown's (a battle-only forme that requires the item). */
  item_formes: Record<string, Record<string, string>>;
  /** Ids of the abilities whose handlers change the holder's forme in battle (sorted). */
  changers: string[];
  /** Ids of the moves whose handlers change the user's forme (Relic Song, Polar Flare, Dive; sorted). */
  move_changers: string[];
  /** Species id to the ids of its battle-only, non-Mega formes (the engine's `battleOnly`). */
  battle_formes: Record<string, string[]>;
  /** The ability ids of every forme (and species) the maps above and `reached` name. */
  abilities: Record<string, string[]>;
  /** Entity id of a move, ability or item to the entity ids (`ability:`, `item:`, `species:`) its handlers set or change into by a literal (Simple Beam, Relic Song). */
  reached: Record<string, string[]>;
  /** Entity ids of the moves (and any other effect) whose reach no team bounds (Metronome): a game that holds one is never routed native. */
  unbounded: string[];
}
