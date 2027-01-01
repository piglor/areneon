// The stay facts: what ONE player's own channel tells about each Pokemon in play since its switch-in, beyond the world facts
// (`world-facts.ts`): the ability an effect gave it, what started each of its volatiles, and its run of one move. The search's world
// writers need them to copy a position. They live in a file of their own, so the hash and the format of the world facts, which other
// identities name, do not move with them. A change of how a fact is computed here bumps `WORLD_BUILDER_FORMAT`, which the search identity
// holds.
//
// Input: the lines of one `OwnChannel`, in order. Nothing here reads an omniscient log, the opponent's team or the engine.
// What the log does not tell is `null` (or absent), never a guess; the world facts refuse a malformed channel, and a reader of both must
// find the same Pokemon in each position.

import type { FactsPlayer, FactsSource, OwnChannel, WorldFactsData } from "./world-facts.ts";

/** What the start line of a volatile says beyond its name and turn. */
export interface StartFacts {
  /** The field after the volatile's name (the move of Disable, the types of a type change); null when there is none. */
  detail: string | null;
  /** The effect named with `[from]`, such as `ability: Cursed Body`. An ability stays named when the volatile starts again. */
  origin: string | null;
  /** Who began it and the position letter it stood in then; null when the log names no Pokemon in play. */
  source: (FactsSource & { letter: string }) | null;
  /** Whether the log showed it take damage since (a Substitute, whose hit points the log does not tell). */
  hit: boolean;
}

export interface StayFacts {
  /** The nickname as the channel shows it. */
  name: string;
  /**
   * The ability an effect gave it since the switch-in or its last permanent forme change (Trace, Skill Swap, Mummy, ...): `id` is null when
   * the log does not name it. Null when the ability is its own.
   */
  ability: { id: string | null } | null;
  /** By volatile id, from `-start` to `-end`; a type change also ends when the Pokemon takes another forme. */
  starts: Record<string, StartFacts>;
  /** How often its latest moves, those another effect made it use included, were the same move (0 before the first). */
  same_moves: number;
  /**
   * True when its latest move was its own, used in the turn that ended last (or this one), and its lines show damage to another Pokemon and no
   * miss, failure or block. Null when they do not tell, and once a turn has passed in which it used no move (a flinch, sleep, a confusion hit).
   */
  last_move_hit: true | null;
  /** The first move it chose with its item at work since the switch-in and since an item was last given or taken: the move a choice lock names. Null before one. */
  item_move: string | null;
  /** Whether Magic Room or Embargo kept its item from working at any moment of the stay: what the item began is then not known. */
  item_was_off: boolean;
  /** Whether an effect took PP from one of its moves during the stay (Spite): a move count alone then does not give its PP. */
  pp_drained: boolean;
}

/** An item that came (`item` is its id) or went (`item` is empty), and the turn it did. */
export interface ItemChange {
  turn: number;
  item: string;
}

/** Each side as the viewer sees it, by position letter; null for a position that is empty now. `item_changes`: by nickname, in order, for the whole battle. `items_were_off`: whether Magic Room or Embargo was up at any moment of the battle. */
export interface StayFactsSides {
  own: Record<string, StayFacts | null>;
  opponent: Record<string, StayFacts | null>;
  item_changes: { own: Record<string, ItemChange[]>; opponent: Record<string, ItemChange[]> };
  items_were_off: boolean;
}

interface Ref {
  side: FactsPlayer;
  letter: string | undefined;
  name: string;
}

const IDENT = /^(p[12])([a-c])?: (.+)$/;
const TAG = /^\[([A-Za-z_]+)\]\s?(.*)$/;
const ABILITY = "ability: ";
/** Kinds that end the lines of a move: whatever follows is another action. */
const BOUNDARY = new Set(["move", "cant", "switch", "drag", "faint", "turn", "upkeep", "", "replace", "swap", "win", "tie"]);
/** Kinds in the lines of a move after which the engine may count it as failed, or as blocked for a target. */
const SETBACK = new Set(["-miss", "-fail", "-immune", "-activate", "-block"]);

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]+/g, "");
/** The effect name of an id-bearing field: `move: Leech Seed` and `Leech Seed` both give `leechseed`. */
const effectId = (text: string): string => toId(text.replace(/^[a-z ]+: /, ""));

const refOf = (text: string | undefined): Ref | null => {
  const match = text === undefined ? null : IDENT.exec(text);
  return match === null ? null : { side: match[1] as FactsPlayer, letter: match[2], name: match[3] as string };
};

/** The stay facts after the given lines. */
export function stayFacts(input: { readonly channel: OwnChannel; readonly data: Pick<WorldFactsData, "action_sources"> }): StayFactsSides {
  const viewer = input.channel.player;
  const actionSources = new Set(input.data.action_sources.map(toId));
  const sides: Record<FactsPlayer, Map<string, StayFacts | null>> = { p1: new Map(), p2: new Map() };
  const lastMoves = new WeakMap<StayFacts, string>();
  let mover: Ref | null = null;
  /** Magic Room is up: no held item works. */
  let itemsOff = false;
  let itemsWereOff = false;
  /** Whom the latest line shows eating its berry again. */
  let chewed: string | null = null;
  let turn = 0;
  /** Who used a move of its own this turn. */
  const moved = new Set<StayFacts>();
  const itemChanges: Record<FactsPlayer, Record<string, ItemChange[]>> = { p1: {}, p2: {} };
  let running: { mon: StayFacts; hit: boolean; setback: boolean } | null = null;

  const inPlay = (ref: Ref | null): StayFacts | null => (ref?.letter === undefined ? null : (sides[ref.side].get(ref.letter) ?? null));
  const give = (ref: Ref | null, ability: string | undefined): void => {
    const mon = inPlay(ref);
    const id = toId(ability ?? "");
    if (mon !== null) mon.ability = { id: id === "" ? null : id };
  };
  const itemTo = (ref: Ref | null, item: string): void => {
    const mon = inPlay(ref);
    if (ref === null || mon === null) return;
    mon.item_move = null;
    (itemChanges[ref.side][ref.name] ??= []).push({ turn, item });
  };
  const sourceOf = (tags: ReadonlyMap<string, string>): StartFacts["source"] => {
    const ref = refOf(tags.get("of")) ?? mover;
    if (ref === null) return null;
    const letter = [...sides[ref.side]].find(([, held]) => held?.name === ref.name)?.[0];
    return letter === undefined ? null : { side: ref.side === viewer ? "own" : "opponent", name: ref.name, letter };
  };

  for (const raw of input.channel.lines) {
    const args: string[] = [];
    const tags = new Map<string, string>();
    const [kind = "", ...fields] = raw.slice(1).split("|");
    for (const field of fields) {
      const tag = TAG.exec(field);
      if (tag === null) args.push(field);
      else tags.set(tag[1] as string, tag[2] as string);
    }
    const ref = refOf(args[0]);
    const mon = inPlay(ref);
    const from = tags.get("from");
    const chewing = chewed;
    chewed = kind === "-activate" && effectId(args[1] ?? "") === "cudchew" ? (args[0] as string) : null;

    if (running !== null) {
      if (BOUNDARY.has(kind)) {
        if (running.hit && !running.setback) running.mon.last_move_hit = true;
        running = null;
      } else if (kind === "-damage" && from === undefined && mon !== running.mon) running.hit = true;
      else if (SETBACK.has(kind)) running.setback = true;
    }

    switch (kind) {
      case "turn":
        turn = Number(args[0]);
        for (const side of Object.values(sides)) for (const held of side.values()) if (held !== null && !moved.has(held)) held.last_move_hit = null;
        moved.clear();
        break;
      case "switch":
      case "drag":
        if (ref?.letter !== undefined) sides[ref.side].set(ref.letter, { name: ref.name, ability: null, starts: {}, same_moves: 0, last_move_hit: null, item_move: null, item_was_off: itemsOff, pp_drained: false });
        break;
      case "faint":
        if (ref?.letter !== undefined) sides[ref.side].set(ref.letter, null);
        break;
      case "swap": {
        if (ref?.letter === undefined) break;
        const to = String.fromCharCode(97 + Number(args[1]));
        const other = sides[ref.side].get(to) ?? null;
        sides[ref.side].set(to, mon);
        sides[ref.side].set(ref.letter, other);
        break;
      }
      case "move": {
        mover = ref;
        if (mon === null) break;
        const move = toId(args[1] ?? "");
        mon.same_moves = lastMoves.get(mon) === move ? mon.same_moves + 1 : 1;
        lastMoves.set(mon, move);
        mon.last_move_hit = null;
        // A move another effect made the Pokemon use (called, reflected, copied) is not its own choice.
        if (from !== undefined && /^(move|ability|item):/.test(from) && !actionSources.has(toId(from))) break;
        moved.add(mon);
        if (!itemsOff && mon.starts.embargo === undefined) mon.item_move ??= move;
        running = { mon, hit: false, setback: tags.has("miss") || tags.has("notarget") };
        break;
      }
      case "-fieldstart":
      case "-fieldend": {
        if (effectId(args[0] ?? "") !== "magicroom") break;
        itemsOff = kind === "-fieldstart";
        itemsWereOff = true;
        for (const side of Object.values(sides)) for (const held of side.values()) if (held !== null) held.item_was_off = true;
        break;
      }
      case "-start": {
        const id = effectId(args[1] ?? "");
        if (mon === null) break;
        if (id === "embargo") mon.item_was_off = itemsWereOff = true;
        const known = mon.starts[id];
        const origin = from ?? null;
        if (known === undefined) mon.starts[id] = { detail: args[2] ?? null, origin, source: sourceOf(tags), hit: false };
        else {
          known.detail = args[2] ?? null;
          if (known.origin?.startsWith(ABILITY) !== true) known.origin = origin;
        }
        break;
      }
      case "-end":
        if (mon !== null) Reflect.deleteProperty(mon.starts, effectId(args[1] ?? ""));
        break;
      case "-ability":
        if (from !== undefined) give(ref, args[1]);
        break;
      case "-transform":
        give(ref, undefined);
        break;
      case "detailschange":
      case "-formechange":
        if (mon === null) break;
        // The forme brings its own types; a permanent one (a Mega Evolution) its own ability too.
        Reflect.deleteProperty(mon.starts, "typechange");
        if (kind === "detailschange") mon.ability = null;
        break;
      case "-item":
      case "-enditem":
        // `-item` without `[from]`, or from Frisk, only shows the item the Pokemon holds.
        if (kind === "-item" && (from === undefined || toId(from) === "abilityfrisk")) break;
        // The second line for a berry that is gone already (the slot may hold another item by now): it weakened a hit, or Cud Chew eats it again.
        if (kind === "-enditem" && (tags.has("weaken") || (chewing !== null && chewing === args[0]))) break;
        // An item that came from another Pokemon left that one: its own line is not always printed (Covet, Magician).
        if (kind === "-item") itemTo(refOf(tags.get("of")), "");
        itemTo(ref, kind === "-item" ? toId(args[1] ?? "") : "");
        break;
      case "-activate": {
        const effect = args[1] ?? "";
        if (effectId(effect) === "skillswap") {
          // The first Pokemon takes the first ability named, the `[of]` Pokemon the second; between allies the log names none.
          give(ref, args[2]);
          give(refOf(tags.get("of")), args[3]);
        } else if (effectId(effect) === "symbiosis") {
          itemTo(ref, "");
          itemTo(refOf(tags.get("of")), toId(args[2] ?? ""));
        } else if (effect.startsWith(ABILITY) && tags.has("ability")) give(refOf(args[2]), effectId(effect)); // `[ability]` names the one the attacker lost
        else if (tags.has("damage")) {
          const struck = mon?.starts[effectId(effect)];
          if (struck !== undefined) struck.hit = true;
        } else if (mon !== null && /^[0-9]+$/.test(args[3] ?? "")) mon.pp_drained = true; // the move and the PP it lost
        break;
      }
      default:
        break;
    }
  }
  const shown = (side: FactsPlayer): Record<string, StayFacts | null> => Object.fromEntries([...sides[side]].sort((a, b) => (a[0] < b[0] ? -1 : 1)));
  const foe = viewer === "p1" ? "p2" : "p1";
  return { own: shown(viewer), opponent: shown(foe), item_changes: { own: itemChanges[viewer], opponent: itemChanges[foe] }, items_were_off: itemsWereOff };
}
