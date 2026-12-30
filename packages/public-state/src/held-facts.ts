// What each opposing Pokemon holds now, which ability is in force on it, and what its set was built with. The shared reader
// (`interpreter.cjs`) keeps one item and one ability per Pokemon and does not follow every way they change: an eaten berry comes back
// with the line of its effect, a Mega Evolution keeps the ability of before, a handed over ability is taken for the Pokemon's own. This
// module follows them by whose the line says they are and by how they came there.
//
// It reads ONE player's own channel and says nothing of that player's own Pokemon (their request states them). It is a module of its
// own with its own format id; the shared reader is not touched. It imports nothing and names no item, form or ability of the game: the
// abilities of the Mega forms are engine data the caller passes. Only protocol wire tokens appear here (`[from]`, `[of]`, `-enditem`,
// `move: Trick`, `ability: Frisk`, ...). `fixtures/held-facts/cases.json` holds the lines and the facts every implementation gives.
//
// The rule for doubt: a fact no line settles is unknown (`null`), never a guess.
//
// Items
//   - `-item` without a source, or from Frisk: the Pokemon holds it, and it is its own unless it got one before.
//   - `-item` from anything else: the Pokemon got it; the one `[of]` names had it until now.
//   - Trick, Switcheroo: each of the two held what the other one gets.
//   - `-enditem`: the item is gone. One that names another item than the one held (a berry eaten again) changes nothing.
//   - Symbiosis: the holder's item goes to the Pokemon `[of]` names.
//   - An effect line (`[from] item: X`, `item: X`): the Pokemon holds X, unless X is the item it has just used up, or a berry it ate
//     that it did not hold (another Pokemon's by Bug Bite or Pluck, or one eaten again): the engine prints the effect after the item is gone.
//     An effect line while a thrown item is on its way (from the Fling until its `-enditem`) may be that item's, so it says nothing.
//     A Fling that fails has no `-enditem`: the wait ends with the next action or with the blank line before the end of the turn.
//   - Poltergeist names the item of its target at each hit. An empty name is a target that has none left, which an earlier line has told.
//   - Cud Chew's `-enditem` names a berry eaten before, not one that is held.
//   - An item can act before the line that says it was handed over: `-enditem` (used up at once) or `-item` (it shows itself), then `-item`.
//     It is then the one received, not the own one. Where the lines allow both, item and own item are unknown. This holds for each item that
//     acted in the action: a stolen one can be used up and replaced by Symbiosis before the line of the theft.
//   - An item another Pokemon takes is not used up: it can come straight back (Thief, then Pickpocket).
//   - The effect line of a used item can follow the Symbiosis that replaced it, and so can the second line of a resist berry (`[weaken]`).
//   - A Mega Evolution shows the stone.
// Abilities
//   - A line that shows one: it is in force; it is the Pokemon's own, or its Mega form's, unless the one in force is borrowed.
//   - A line that hands one over: the one in force is borrowed until the Pokemon leaves the field or Mega Evolves. The line may name the one
//     it replaces.
//   - The ability it gave up may show its effect once more in the same action (Poison Touch after Mummy): that says nothing of the one in force.
//     Where it is not known which one it gave up, no ability shown in that action settles the one in force.
//   - Transform borrows the copied Pokemon's ability: known only if that one is an opposing Pokemon too.
//   - A Mega Evolution puts the form's ability in force.
// Moves
//   - A move the Pokemon used is its own, unless another effect called it (`[from]`), it has copied another Pokemon since it entered the field
//     (the moves are that one's), or it is Struggle, which no set holds.
//   - A called move that goes on in the next turn (a charge, a rampage) names its caller no more when a choice item forbids it. Such a line has
//     no animation (`[still]`), as the first turn of a chosen charge has: it says nothing if that move was called since
//     the Pokemon entered or last chose one, whatever else was called in between (Magic Bounce).
// Whether an ability is suppressed is the shared reader's `ability_suppressed`; this module says which one it is.
//
// Illusion: what the lines said of the Pokemon shown goes to the real one with `|replace|`, and the one shown is again as it was before.
// Until then the disguised Pokemon's facts stand under the name it shows, and they stay there when it leaves without a `|replace|`: no line
// tells the two apart. A reader of a team that may hold an Illusion user has to allow for that.
// A second entry under a name that is already on the field is a `phantom`. A fainted Pokemon that enters
// again without a revival was an Illusion user: the name starts over with nothing known.
// `held-facts/3` only: if the Pokemon shown first turns out to be the disguise, the phantom beside it was the real one. The reveal then
// gives the name what the lines said of that phantom, also when it has left since. Before the reveal nothing says which is which.

/** The format of the derivation: bump when how a fact is computed from the lines changes. */
export const HELD_FACTS_FORMAT = "held-facts/2";
/**
 * The format with the Illusion rule corrected: the reveal of a disguise gives the Pokemon it was shown as what the lines said of that
 * Pokemon while both were out. It has to be asked for; everything that names no format gets `HELD_FACTS_FORMAT`.
 */
export const HELD_FACTS_CORRECTED = "held-facts/3";
export type HeldFactsFormat = typeof HELD_FACTS_FORMAT | typeof HELD_FACTS_CORRECTED;

/** Data of the pinned engine, passed by the caller. */
export interface HeldFactsData {
  /** Species id of each Mega form to the id of its ability. A form that is not here has an unknown ability. */
  readonly mega_abilities: Readonly<Record<string, string>>;
}

/** The facts of one opposing Pokemon that has been named. */
export interface HeldFacts {
  readonly name: string;
  /** Its position on the field, or null on the bench. */
  readonly position: string | null;
  /** A second entry under a name that is on the field already (one of the two is an Illusion user). */
  readonly phantom: boolean;
  /** The item it holds now; null with `item_known` is none, null without is unknown. */
  readonly item: string | null;
  readonly item_known: boolean;
  /** It has lost an item and holds none since. */
  readonly item_lost: boolean;
  /** The ability in force on it now, or null: unknown. */
  readonly ability: string | null;
  /** The ability in force was handed over or copied: it is not its set's, nor its Mega form's. */
  readonly ability_borrowed: boolean;
  /** The item its set was built with, or null: unknown. */
  readonly own_item: string | null;
  /** The ability its set was built with, or null: unknown. */
  readonly own_ability: string | null;
  /** The moves of its set it has used, in the order they were first used. */
  readonly own_moves: readonly string[];
}

export interface HeldFactsTracker {
  /** Read one line of the player's own channel. */
  feed(raw: string): void;
  /** The opposing Pokemon named so far, in the order they were first named, then the phantoms by position. */
  snapshot(): HeldFacts[];
}

export class HeldFactsError extends Error {
  override name = "HeldFactsError";
}

interface Act {
  item: string;
  ended: boolean;
  /** It was known to hold nothing. */
  nothing: boolean;
  ownItem: string | null;
}

interface Entry {
  item: string | null;
  known: boolean;
  lost: boolean;
  /** It got an item from elsewhere, so the one it holds says nothing of its set. */
  received: boolean;
  /** In an item swap, before the line that says what it got: what is said of its item in between is said of the received one. */
  swapping: boolean;
  /** It had got an item from elsewhere before its last item swap: what it gave away says nothing of its set. */
  given: boolean;
  /** The items that acted in an action, which a line may still say were handed over before: whether each ended, and what was known before it. */
  early: { action: number; acts: readonly Act[] };
  /** The next item that ends is a berry eaten again. */
  chewing: boolean;
  /** The last item that ended, and the last one it ate that was not in its hands (another's, or one eaten again): their effect lines come after. */
  ended: string | null;
  ate: string | null;
  ability: string | null;
  borrowed: boolean;
  /** The ability it gave up last, and in which action: its effect may still be shown after the line that replaced it. */
  gave: { action: number; ability: string | null } | null;
  evolved: boolean;
  /** The Mega form's ability. */
  form: string | null;
  species: string | null;
  ownItem: string | null;
  ownAbility: string | null;
  /** It has the moves of the Pokemon it copied. */
  copying: boolean;
  /** The moves other effects called since it entered or last chose one: one may go on in the turns after, on a line that names no caller. */
  called: readonly string[];
  ownMoves: readonly string[];
  fainted: boolean;
}

type Change =
  | { do: "enter" | "leave" | "faint" | "revive" }
  | { do: "species"; species: string }
  | { do: "mega"; stone: string }
  | { do: "holds"; item: string; effect: boolean }
  /** `ends`: used up or destroyed. `loses`: another Pokemon has it now. */
  | { do: "ends" | "loses"; item: string }
  | { do: "swaps" | "chews" | "copies" }
  /** `still`: the line shows no animation, as when a choice item forbids a move that goes on. */
  | { do: "uses"; move: string; still: boolean }
  | { do: "called"; move: string }
  /** `by`: how it came. A used item is followed by Symbiosis; a thief holds nothing; the rest name what is held from then on. */
  | { do: "gets"; item: string; by: "swap" | "theft" | "symbiosis" | "return" }
  | { do: "had"; item: string }
  /** `held-facts/3` for `had`: the entry it is applied to has a say too, not only the one shown then: it may have got an item before. */
  | { do: "traded"; item: string }
  | { do: "ate"; item: string }
  | { do: "shows"; ability: string }
  | { do: "borrows"; ability: string | null; replaced: string | null };

/** A change and the number of the action (move, entry, end of turn) it was said in. */
type Said = Change & { action: number };

interface Occupant {
  name: string;
  entry: Entry;
  phantom: boolean;
  /**
   * What was known of the name before this appearance (`held-facts/3`: with what was said since of a phantom beside it that has left), and
   * what the lines said since.
   */
  before: Entry;
  changes: Said[];
}

const blank = (): Entry => ({ item: null, known: false, lost: false, received: false, swapping: false, given: false, early: { action: 0, acts: [] }, chewing: false, ended: null, ate: null, ability: null, borrowed: false, gave: null, evolved: false, form: null, species: null, ownItem: null, ownAbility: null, copying: false, called: [], ownMoves: [], fainted: false });

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
const REF = /^(p[12])([a-c])?: (.*)$/;
const ITEM = "item: ";
const ABILITY = "ability: ";
const SWAPS = ["movetrick", "moveswitcheroo"];
/** The sources of an `-ability` line whose `[of]` Pokemon has the same ability in force. */
const COPIES = ["abilitytrace", "moveroleplay", "moveentrainment"];
/** The lines that begin something new: an item handed over names one that acted since the last of them. */
const ACTIONS = ["move", "switch", "drag", "cant", "upkeep", "turn"];
const ILLUSION = "illusion";
/** The move of a Pokemon with no move left. */
const STRUGGLE = "struggle";

/** Follow the opposing side of `player` through that player's own channel. */
export function createHeldFacts(player: string, data: HeldFactsData, format: HeldFactsFormat = HELD_FACTS_FORMAT): HeldFactsTracker {
  if (player !== "p1" && player !== "p2") throw new HeldFactsError("held-facts: no such player");
  const side = player === "p1" ? "p2" : "p1";
  const corrected = format === HELD_FACTS_CORRECTED;
  const named = new Map<string, Entry>();
  const field = new Map<string, Occupant>();
  /** The two Pokemon of the last item swap: who they are and whether each had got an item before it. */
  let swap: { who: string; received: boolean }[] = [];
  let action = 0;
  /** A Fling whose item has not ended yet. */
  let flying = false;

  const formOf = (entry: Entry): string | null => (entry.species !== null && Object.hasOwn(data.mega_abilities, entry.species) ? (data.mega_abilities[entry.species] as string) : null);

  /** The items that acted in this action, without `item`. */
  const acts = (entry: Entry, now: number, item: string): readonly Act[] => (entry.early.action === now ? entry.early.acts.filter((one) => one.item !== item) : []);

  /** An item that was handed over, by another Pokemon, and may have acted before the line that says so. */
  function got(entry: Entry, { item, by, action: now }: Said & { do: "gets" }): void {
    const early = entry.early.action === now ? entry.early.acts.find((one) => one.item === item) : undefined;
    entry.early = { action: now, acts: acts(entry, now, item) };
    entry.received = true;
    if (by === "swap" && entry.swapping) {
      entry.swapping = false;
      if (entry.known) return;
    }
    if (by === "symbiosis" && early?.ended === true && early.nothing) return;
    if (by === "theft" && early !== undefined) {
      entry.ownItem = early.ownItem;
      if (early.ended) {
        // Only empty hands steal. It held nothing before, or holds another item since: the stolen one is used up. Else its own may have been
        // used up in the same move, and it holds the stolen one.
        if (!early.nothing && entry.item === null) [entry.known, entry.lost] = [false, false];
        return;
      }
    }
    entry.item = item;
    entry.known = true;
    entry.lost = false;
    // Symbiosis answers a used item, whose effect may be shown after it.
    if (by !== "symbiosis") entry.ended = null;
  }

  function apply(entry: Entry, change: Said): void {
    switch (change.do) {
      case "enter":
      case "leave":
        entry.borrowed = false;
        entry.copying = false;
        entry.called = [];
        entry.ability = entry.evolved ? entry.form : entry.ownAbility;
        return;
      case "faint":
        entry.fainted = true;
        return;
      case "revive":
        entry.fainted = false;
        return;
      case "species":
        entry.species = change.species;
        return;
      case "mega":
        entry.evolved = true;
        entry.borrowed = false;
        entry.form = formOf(entry);
        entry.ability = entry.form;
        entry.item = change.stone;
        entry.known = true;
        entry.lost = false;
        entry.ownItem = change.stone;
        return;
      case "holds":
        if (change.effect && (entry.ate === change.item || (entry.known && entry.item !== change.item && entry.ended === change.item))) return;
        entry.early = { action: change.action, acts: [...acts(entry, change.action, change.item), { item: change.item, ended: false, nothing: entry.known && entry.item === null, ownItem: entry.ownItem }] };
        // It holds something no line gave it: where it came from is not known.
        if (entry.known && entry.item !== change.item) entry.received = true;
        entry.item = change.item;
        entry.known = true;
        entry.lost = false;
        if (!entry.received) entry.ownItem ??= change.item;
        return;
      case "ends":
        if (entry.chewing) {
          entry.chewing = false;
          entry.ate = change.item;
          return;
        }
        if (entry.item !== null && change.item !== "" && entry.item !== change.item) {
          entry.ate = change.item;
          return;
        }
        entry.early = { action: change.action, acts: [...acts(entry, change.action, change.item), ...(entry.item === null ? [{ item: change.item, ended: true, nothing: entry.known, ownItem: entry.ownItem }] : [])] };
        if (!entry.known && !entry.received && change.item !== "") entry.ownItem ??= change.item;
        entry.item = null;
        entry.known = true;
        entry.lost = true;
        if (change.item !== "") entry.ended = change.item;
        return;
      case "loses":
        if (!entry.known && !entry.received && change.item !== "") entry.ownItem ??= change.item;
        [entry.item, entry.known, entry.lost] = [null, true, true];
        return;
      case "swaps":
        entry.given = entry.received;
        [entry.item, entry.known, entry.lost, entry.received, entry.swapping, entry.ended] = [null, false, false, true, true, null];
        return;
      case "copies":
        entry.copying = true;
        return;
      case "called":
        entry.called = [...entry.called, change.move];
        return;
      case "uses":
        if (change.still && entry.called.includes(change.move)) return;
        entry.called = [];
        if (!entry.copying && !entry.ownMoves.includes(change.move)) entry.ownMoves = [...entry.ownMoves, change.move];
        return;
      case "chews":
        entry.chewing = true;
        return;
      case "gets":
        return got(entry, change);
      case "had":
        entry.ownItem ??= change.item;
        return;
      case "traded":
        if (!entry.given) entry.ownItem ??= change.item;
        return;
      case "ate":
        entry.ate = change.item;
        return;
      case "shows":
        if (entry.borrowed && entry.gave?.action === change.action && (entry.gave.ability ?? change.ability) === change.ability) return;
        entry.ability = change.ability;
        if (entry.borrowed) return;
        if (entry.evolved) entry.form = change.ability;
        else entry.ownAbility = change.ability;
        return;
      case "borrows":
        if (!entry.borrowed && change.replaced !== null) apply(entry, { do: "shows", ability: change.replaced, action: change.action });
        entry.gave = { action: change.action, ability: change.replaced ?? entry.ability };
        entry.borrowed = true;
        entry.ability = change.ability;
        return;
    }
  }

  const ref = (text: string | undefined): { letter: string | undefined; name: string } | null => {
    const found = text === undefined ? null : REF.exec(text);
    return found === null || found[1] !== side ? null : { letter: found[2], name: found[3] as string };
  };
  const byName = (name: string): Entry => {
    const entry = named.get(name) ?? blank();
    named.set(name, entry);
    return entry;
  };
  /** The entry a reference names: the Pokemon in that position, else the one of that name. Null for the player's own. */
  function find(text: string | undefined): { entry: Entry; occupant: Occupant | undefined } | null {
    const who = ref(text);
    if (who === null) return null;
    const there = who.letter === undefined ? undefined : field.get(who.letter);
    if (there !== undefined && there.name === who.name) return { entry: there.entry, occupant: there };
    const entry = byName(who.name);
    return { entry, occupant: [...field.values()].find((one) => one.entry === entry) };
  }
  function say(text: string | undefined, change: Change): void {
    const found = find(text);
    if (found === null) return;
    const said = { ...change, action };
    apply(found.entry, said);
    found.occupant?.changes.push(said);
  }

  /** The other Pokemon on the field that is shown under the name of `one`; its entry is the name's when `one` is a phantom. */
  const beside = (one: Occupant): Occupant | undefined => [...field.values()].find((other) => other !== one && other.name === one.name && other.phantom !== one.phantom);

  /** A revival names a Pokemon off the field, so never the disguise: the real one may be the phantom, or have left while the disguise was out. */
  function reviveReal(text: string): void {
    const who = ref(text);
    if (who === null || who.letter !== undefined) return;
    for (const one of [...field.values()].filter((shown) => shown.name === who.name)) {
      one.before.fainted = false;
      if (!one.phantom) continue;
      const said = { do: "revive", action } as const;
      apply(one.entry, said);
      one.changes.push(said);
    }
  }

  function enter(text: string, species: string): void {
    const who = ref(text);
    if (who?.letter === undefined) return;
    const previous = field.get(who.letter);
    if (previous !== undefined) {
      apply(previous.entry, { do: "leave", action });
      const first = corrected && previous.phantom ? beside(previous) : undefined;
      // It was the real one if the first turns out to be the disguise: that is when `before` is read.
      if (first !== undefined) for (const change of [...previous.changes, { do: "leave", action } as const]) apply(first.before, change);
    }
    field.delete(who.letter);
    let entry = byName(who.name);
    const phantom = [...field.values()].some((one) => one.entry === entry);
    if (phantom) entry = blank();
    else if (entry.fainted) named.set(who.name, (entry = blank()));
    field.set(who.letter, { name: who.name, entry, phantom, before: { ...entry }, changes: [] });
    say(text, { do: "enter" });
    say(text, { do: "species", species });
  }

  function unmask(text: string, species: string): void {
    const who = ref(text);
    const shown = who?.letter === undefined ? undefined : field.get(who.letter);
    if (who?.letter === undefined || shown === undefined) return;
    if (shown.name !== who.name) {
      if (!shown.phantom) named.set(shown.name, shown.before);
      const real = corrected && !shown.phantom ? beside(shown) : undefined;
      if (real !== undefined) {
        [real.entry, real.phantom, real.before] = [shown.before, false, { ...shown.before }];
        for (const change of real.changes) apply(real.entry, change);
      }
      const entry = byName(who.name);
      const before = { ...entry };
      for (const change of shown.changes) apply(entry, change);
      field.set(who.letter, { name: who.name, entry, phantom: false, before, changes: shown.changes });
    }
    say(text, { do: "species", species });
    say(text, { do: "shows", ability: ILLUSION });
  }

  /** What a line says of who holds an item because of its effect. */
  function itemEffect(kind: string, who: string, args: readonly string[], from: string | undefined, of: string | undefined): void {
    const what = args[1] ?? "";
    if (kind === "-activate" && toId(what) === "abilitycudchew") say(who, { do: "chews" });
    if (kind === "-activate" && toId(what) === "movepoltergeist" && args[2] !== undefined && args[2] !== "") say(who, { do: "holds", item: toId(args[2]), effect: false });
    if (!flying && (kind === "-activate" || kind === "-block") && what.startsWith(ITEM)) say(who, { do: "holds", item: toId(what.slice(ITEM.length)), effect: true });
    if (flying) return;
    // The `[of]` Pokemon of a healing is the one that was hit, not the holder.
    if (from?.startsWith(ITEM) === true && !(kind === "-heal" && of !== undefined)) say(of ?? who, { do: "holds", item: toId(from.slice(ITEM.length)), effect: true });
  }

  function item(who: string, name: string, from: string | undefined, of: string | undefined): void {
    const source = toId(from ?? "");
    if (from === undefined || source === "abilityfrisk") return say(who, { do: "holds", item: name, effect: false });
    if (SWAPS.includes(source)) {
      const other = swap.find((one) => one.who !== who);
      if (other !== undefined && swap.length === 2 && !other.received) say(other.who, { do: corrected ? "traded" : "had", item: name });
      return say(who, { do: "gets", item: name, by: "swap" });
    }
    say(of, { do: "loses", item: name });
    say(who, { do: "gets", item: name, by: of === undefined ? "return" : "theft" });
  }

  /** What a line says of abilities. */
  function ability(kind: string, who: string, args: readonly string[], from: string | undefined, of: string | undefined, old: string | undefined): void {
    const what = args[1] ?? "";
    if (kind === "-ability") {
      const id = toId(what);
      if (from === undefined && of === undefined) return say(who, { do: "shows", ability: id });
      if (COPIES.includes(toId(from ?? ""))) say(of, { do: "shows", ability: id });
      return say(who, { do: "borrows", ability: id, replaced: toId(args[2] ?? "") || null });
    }
    if (kind === "-activate" && toId(what).endsWith("skillswap") && of !== undefined) {
      const [first, second] = [find(who)?.entry, find(of)?.entry];
      // Between two opposing Pokemon the line names neither ability: each has what the other had, as far as that is known.
      const [got, gave] = [toId(args[2] ?? "") || (second?.ability ?? null), toId(args[3] ?? "") || (first?.ability ?? null)];
      say(who, { do: "borrows", ability: got, replaced: gave });
      return say(of, { do: "borrows", ability: gave, replaced: got });
    }
    if (kind === "-end" && what.startsWith(ABILITY)) return;
    if (what.startsWith(ABILITY)) {
      const id = toId(what.slice(ABILITY.length));
      say(kind === "-block" && of !== undefined ? of : who, { do: "shows", ability: id });
      if (old !== undefined) say(args[2], { do: "borrows", ability: id, replaced: toId(old) });
      return;
    }
    if (from?.startsWith(ABILITY) !== true) return;
    const id = toId(from.slice(ABILITY.length));
    // An item line names the taker first, but Frisk's names the one it looked at. A healing's `[of]` may be either of the two.
    if (kind === "-item") say(id === "frisk" ? of : who, { do: "shows", ability: id });
    else if (kind !== "-enditem" && !(kind === "-heal" && of !== undefined)) say(of ?? who, { do: "shows", ability: id });
  }

  function feed(raw: string): void {
    const [, kind = "", ...parts] = raw.split("|");
    if (kind === "split") throw new HeldFactsError("held-facts: a |split| marker holds the other player's half");
    const args = parts.filter((part) => !part.startsWith("["));
    const tag = (name: string): string | undefined => parts.find((part) => part.startsWith(`[${name}] `))?.slice(name.length + 3);
    const [from, of, who] = [tag("from"), tag("of"), args[0] ?? ""];
    const species = toId((args[1] ?? "").split(",")[0] as string);
    if (ACTIONS.includes(kind)) {
      action += 1;
      flying = kind === "move" && toId(args[1] ?? "") === "fling";
    }
    // The blank line before the end of the turn: a Fling that failed has thrown nothing.
    if (kind === "") flying = false;
    switch (kind) {
      case "switch":
      case "drag":
        return enter(who, species);
      case "replace":
        return unmask(who, species);
      case "detailschange":
        return say(who, { do: "species", species });
      case "swap": {
        const one = ref(who)?.letter;
        if (one === undefined) return;
        const other = String.fromCharCode(97 + Number(args[1]));
        const [here, there] = [field.get(one), field.get(other)];
        for (const [letter, occupant] of [[one, there], [other, here]] as const) {
          if (occupant === undefined) field.delete(letter);
          else field.set(letter, occupant);
        }
        return;
      }
      case "faint":
        return say(who, { do: "faint" });
      case "-mega":
        return say(who, { do: "mega", stone: toId(args[2] ?? "") });
      case "-item":
        ability(kind, who, args, from, of, undefined);
        return item(who, toId(args[1] ?? ""), from, of);
      case "-enditem":
        // The effect of a berry whose end an earlier line has told; the partner may have handed over another one since.
        if (parts.includes("[weaken]")) return;
        if (toId(from ?? "") === "movefling") flying = false;
        say(who, { do: parts.includes("[silent]") ? "loses" : "ends", item: toId(args[1] ?? "") });
        if (from === "stealeat") say(of, { do: "ate", item: toId(args[1] ?? "") });
        return;
      case "-transform": {
        ability(kind, who, args, from, of, undefined);
        say(who, { do: "copies" });
        return say(who, { do: "borrows", ability: find(args[1])?.entry.ability ?? null, replaced: null });
      }
      default:
        if (!kind.startsWith("-") && kind !== "move" && kind !== "cant") return;
        if (kind === "move" && from !== undefined) say(who, { do: "called", move: toId(args[1] ?? "") });
        else if (kind === "move" && toId(args[1] ?? "") !== STRUGGLE) say(who, { do: "uses", move: toId(args[1] ?? ""), still: parts.includes("[still]") });
        if (kind === "-heal" && ref(who) !== null && find(who)?.entry.fainted === true) say(who, { do: "revive" });
        if (corrected && kind === "-heal") reviveReal(who);
        if (kind === "-activate" && SWAPS.includes(toId(args[1] ?? "")) && of !== undefined) {
          swap = [who, of].map((one) => ({ who: one, received: find(one)?.entry.received ?? true }));
          for (const one of [who, of]) say(one, { do: "swaps" });
        }
        if (kind === "-activate" && toId(args[1] ?? "") === "abilitysymbiosis" && args[2] !== undefined) {
          say(who, { do: "loses", item: toId(args[2]) });
          say(of, { do: "gets", item: toId(args[2]), by: "symbiosis" });
        }
        itemEffect(kind, who, args, from, of);
        ability(kind, who, args, from, of, tag("ability"));
    }
  }

  const facts = (name: string, entry: Entry, position: string | null, phantom: boolean): HeldFacts => ({ name, position, phantom, item: entry.item, item_known: entry.known, item_lost: entry.lost, ability: entry.ability, ability_borrowed: entry.borrowed, own_item: entry.ownItem, own_ability: entry.ownAbility, own_moves: entry.ownMoves });
  return {
    feed,
    snapshot() {
      const on = [...field].sort(([a], [b]) => (a < b ? -1 : 1));
      return [
        ...[...named].map(([name, entry]) => facts(name, entry, on.find(([, one]) => one.entry === entry)?.[0] ?? null, false)),
        ...on.filter(([, one]) => one.phantom).map(([letter, one]) => facts(one.name, one.entry, letter, true)),
      ];
    },
  };
}
