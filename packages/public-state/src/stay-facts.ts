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
  /** How often its latest moves were the same move (0 before the first). */
  same_moves: number;
  /** True when the lines of its latest move show damage to another Pokemon and no miss, failure or block; null when they do not tell. */
  last_move_hit: true | null;
  /** The first move it chose with its item at work since the switch-in and since an item was last given or taken: the move a choice lock names. Null before one. */
  item_move: string | null;
  /** Whether Magic Room or Embargo kept its item from working at any moment of the stay: what the item began is then not known. */
  item_was_off: boolean;
}

/** Each side as the viewer sees it, by position letter; null for a position that is empty now. `fields`: who used the move that set a field condition or terrain, by its id, for the lines that do not name the Pokemon themselves. */
export interface StayFactsSides {
  own: Record<string, StayFacts | null>;
  opponent: Record<string, StayFacts | null>;
  fields: Record<string, FactsSource>;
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
  let running: { mon: StayFacts; hit: boolean; setback: boolean } | null = null;

  const inPlay = (ref: Ref | null): StayFacts | null => (ref?.letter === undefined ? null : (sides[ref.side].get(ref.letter) ?? null));
  const give = (ref: Ref | null, ability: string | undefined): void => {
    const mon = inPlay(ref);
    const id = toId(ability ?? "");
    if (mon !== null) mon.ability = { id: id === "" ? null : id };
  };
  const fieldSetters: Record<string, FactsSource> = {};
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

    if (running !== null) {
      if (BOUNDARY.has(kind)) {
        if (running.hit && !running.setback) running.mon.last_move_hit = true;
        running = null;
      } else if (kind === "-damage" && from === undefined && mon !== running.mon) running.hit = true;
      else if (SETBACK.has(kind)) running.setback = true;
    }

    switch (kind) {
      case "switch":
      case "drag":
        if (ref?.letter !== undefined) sides[ref.side].set(ref.letter, { name: ref.name, ability: null, starts: {}, same_moves: 0, last_move_hit: null, item_move: null, item_was_off: itemsOff });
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
        // A move another effect made the Pokemon use (called, reflected, copied) is not its own choice.
        if (mon === null || (from !== undefined && /^(move|ability|item):/.test(from) && !actionSources.has(toId(from)))) break;
        const move = toId(args[1] ?? "");
        mon.same_moves = lastMoves.get(mon) === move ? mon.same_moves + 1 : 1;
        lastMoves.set(mon, move);
        mon.last_move_hit = null;
        if (!itemsOff && mon.starts.embargo === undefined) mon.item_move ??= move;
        running = { mon, hit: false, setback: tags.has("miss") || tags.has("notarget") };
        break;
      }
      case "-fieldstart":
      case "-fieldend": {
        const field = effectId(args[0] ?? "");
        Reflect.deleteProperty(fieldSetters, field);
        if (kind === "-fieldstart" && mover !== null && args[0]?.startsWith("move: ") === true) fieldSetters[field] = { side: mover.side === viewer ? "own" : "opponent", name: mover.name };
        if (field !== "magicroom") break;
        itemsOff = kind === "-fieldstart";
        for (const side of Object.values(sides)) for (const held of side.values()) if (held !== null) held.item_was_off = true;
        break;
      }
      case "-start": {
        const id = effectId(args[1] ?? "");
        if (mon === null) break;
        if (id === "embargo") mon.item_was_off = true;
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
        if (mon !== null && (kind === "-enditem" || (from !== undefined && toId(from) !== "abilityfrisk"))) mon.item_move = null;
        break;
      case "-activate": {
        const effect = args[1] ?? "";
        if (effectId(effect) === "skillswap") {
          // The first Pokemon takes the first ability named, the `[of]` Pokemon the second; between allies the log names none.
          give(ref, args[2]);
          give(refOf(tags.get("of")), args[3]);
        } else if (effect.startsWith(ABILITY) && tags.has("ability")) give(refOf(args[2]), effectId(effect)); // `[ability]` names the one the attacker lost
        else if (tags.has("damage")) {
          const struck = mon?.starts[effectId(effect)];
          if (struck !== undefined) struck.hit = true;
        }
        break;
      }
      default:
        break;
    }
  }
  const shown = (side: FactsPlayer): Record<string, StayFacts | null> => Object.fromEntries([...sides[side]].sort((a, b) => (a[0] < b[0] ? -1 : 1)));
  return { own: shown(viewer), opponent: shown(viewer === "p1" ? "p2" : "p1"), fields: fieldSetters };
}
