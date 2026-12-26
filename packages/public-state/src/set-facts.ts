// The opponent's half as the belief reads it: what each opposing Pokemon's SET is known to hold, from the held facts (`held-facts.ts`).
//
// The shared reader's Pokemon says what is on it now, with one item, one ability and one list of moves. A set is another question: a berry that
// was eaten was still its item, an ability got from Skill Swap never was its ability, and a move used after Transform is another Pokemon's. So
// four things are replaced in each Pokemon of the opponent's half, and everything else stays the reader's:
//   item, item_known          the item the set was built with, once a line proved it; never the item it holds now
//   ability                   the ability the set was built with; of a Mega Evolved Pokemon its form's, once shown
//   ability_received          the ability in force was handed over or copied, so what the battle shows of it is not the set's
//   moves_revealed            the moves of the set it has used, and none it copied
// A half made here says so (`set_facts`), and the belief refuses one that has seen a Pokemon in play and does not.
import { createHeldFacts, HELD_FACTS_FORMAT, type HeldFacts } from "./held-facts.ts";
import type { PublicMon, PublicSide } from "./index.ts";

export interface SetFactsReader {
  /** Read one line of the player's own channel. */
  feed(raw: string): void;
  /** `opponent` (the shared reader's, after the same lines) with what is known of the sets. The input is not changed. */
  side(opponent: PublicSide): PublicSide;
}

/** The facts of one Pokemon of the reader's roster, or undefined while no line has named it. */
export const factsOf = (facts: readonly HeldFacts[], mon: PublicMon): HeldFacts | undefined =>
  facts.find((one) => (mon.phantom === true ? one.phantom && one.position === mon.active_slot : !one.phantom && one.name === mon.name));

export function createSetFacts(player: string): SetFactsReader {
  // The belief knows the ability of each Mega form itself, so the tracker is given none: it tells what a line showed.
  const tracker = createHeldFacts(player, { mega_abilities: {} });
  return {
    feed: (raw) => tracker.feed(raw),
    side(opponent) {
      const facts = tracker.snapshot();
      const roster = opponent.roster.map((mon): PublicMon => {
        const one = factsOf(facts, mon);
        const item = one?.own_item ?? null;
        const borrowed = one?.ability_borrowed ?? false;
        const evolved = borrowed ? null : (one?.ability ?? null);
        return { ...mon, item, item_known: item !== null, item_lost: false, item_received: false, ability: mon.mega ? evolved : (one?.own_ability ?? null), ability_received: borrowed, moves_revealed: [...(one?.own_moves ?? [])] };
      });
      return { ...opponent, roster, set_facts: HELD_FACTS_FORMAT };
    },
  };
}

/** `createSetFacts` over a whole channel. */
export function setFactsSide(player: string, lines: readonly string[], opponent: PublicSide): PublicSide {
  const reader = createSetFacts(player);
  for (const line of lines) reader.feed(line);
  return reader.side(opponent);
}
