// The targeted battles for an effect whose source changed between the start of a move and its use. The engine marks the move in use with what
// holds as it starts (its user's ability, its priority, its target type) and reads the mark later: another copy of the move, or a user that has
// another ability or type by then, must not change the answer. Four ways bring that about; in each an ability is passed on by exchanges:
//   given      the user gets an ability its species may never have, then uses a move that acts on a foe (also a guard that acts on who touches it)
//   retyped    the user gets an ability from its ally that changes its type as a move starts
//   refreshed  the user took the type of a first move with that ability, gets it back unspent, and changes its type again
//   received   the user takes the ability of the ally that its own move knocks out
// A fifth is about what the engine asks once and keeps, or asks anew at every request, when an item changes hands:
//   gained     the user gets an item in the battle that changes its choices or a later turn: its own Mega Stone, a Choice item, a berry
// And two are about a user that moves twice in one turn, so that its second move meets what the first one started:
//   repeated   its ally makes it use a move again at once: a rampage, a move that charges or needs a rest, one a Choice item locks
//   bounced    it is in a rampage and sends a status move back with an ability its ally passed on
// No set of the campaign's pool can do this, so these sets are built: species, ability and moves from the format's team vocabulary, and the
// engine's validator judges every team as it judges the others.
import type { BattleTrace, Seat } from "@areneon/differential/battle";
import type { Actor, PokemonSet } from "@areneon/showdown-bridge";
import type { ChangedSourceLists } from "./differential-targeted-list.ts";

export type SourceChange =
  | { by: "given"; ability: string; move: string; shield: string }
  | { by: "retyped" | "refreshed"; ability: string; move: string; type: string; shield: string }
  | { by: "received"; ability: string; move: string; gained: string }
  | Gain
  | Again;
/** `guard` is the move of a foe that blocks the second use, or none; `item` the Choice item of the user, or none. */
export type Again = { by: "repeated"; move: string; item: string; guard: string } | { by: "bounced"; ability: string; move: string; guard: string };
/** `means` is the move or the ability that brings the item. */
export type Gain = { by: "gained"; means: string; item: string };
type Marked = Exclude<SourceChange, Gain | Again>;
const again = (c: SourceChange): c is Again => c.by === "repeated" || c.by === "bounced";

export const sourceChangeName = (c: SourceChange): string => {
  if (c.by === "gained") return `${c.means} > gained item:${c.item}`;
  if (again(c)) return [c.move, c.by === "repeated" ? "repeated" : `bounced ability:${c.ability}`, ...("item" in c && c.item !== "" ? [`held item:${c.item}`] : []), ...(c.guard === "" ? [] : [c.guard])].join(" > ");
  return [c.move, `${c.by} ability:${c.ability}`, ...(c.by === "received" ? [`gains ability:${c.gained}`] : [...("type" in c ? [`from type:${c.type}`] : []), c.shield])].join(" > ");
};

/** Every way the lists name, in a fixed order. */
export function sourceChanges(lists: ChangedSourceLists): SourceChange[] {
  const out: SourceChange[] = [];
  for (const ability of lists.carried_abilities) {
    const shields = [...lists.effect_shields, ...(lists.priority_abilities.includes(ability) ? lists.start_shields : [])];
    for (const move of lists.effect_moves) for (const shield of shields) out.push({ by: "given", ability, move, shield });
  }
  for (const by of ["retyped", "refreshed"] as const) {
    for (const ability of lists.retyping_abilities) {
      for (const move of lists.start_moves) for (const type of lists.types) for (const shield of lists.start_shields) out.push({ by, ability, move, type, shield });
    }
  }
  for (const ability of lists.inheriting_abilities) {
    for (const move of lists.ally_moves) for (const gained of lists.inherited_abilities) out.push({ by: "received", ability, move, gained });
  }
  for (const means of [...lists.gain_moves, ...lists.gain_abilities.striking, ...lists.gain_abilities.struck, ...lists.gain_abilities.ally]) for (const item of lists.gained_items) out.push({ by: "gained", means, item });
  for (const move of lists.repeated_moves) {
    for (const guard of ["", ...lists.guards]) out.push({ by: "repeated", move, item: "", guard });
    for (const item of lists.choice_items) out.push({ by: "repeated", move, item, guard: "" });
  }
  for (const ability of lists.bouncing_abilities) for (const move of lists.rampages) for (const guard of lists.guards) out.push({ by: "bounced", ability, move, guard });
  return out;
}

export interface SourceMove {
  id: string;
  type: string;
  category: string;
  target: string;
  priority: number;
  flags: Record<string, unknown>;
  stallingMove?: boolean;
  volatileStatus?: string;
  terrain?: string;
  boosts?: unknown;
  heal?: unknown;
  selfSwitch?: unknown;
}
export interface SourceDex {
  species: { get(name: string): { num: number; name: string; baseSpecies: string; types: string[]; isMega?: boolean; battleOnly?: unknown } };
  abilities: { get(name: string): Record<string, unknown> };
  moves: { get(name: string): SourceMove };
  items: { get(name: string): { megaStone?: Record<string, string> } };
}
export interface Roster {
  id: string;
  abilities: string[];
  moves: string[];
}

/** The four Pokemon a battle is about: the user of the move and its ally, and opposite one that exchanges abilities or puts up the shield, and its partner. */
export type Role = "user" | "ally" | "swapper" | "partner";
const PLACES: Record<Role, { slot: number; moving: boolean }> = { user: { slot: 0, moving: true }, ally: { slot: 1, moving: true }, swapper: { slot: 0, moving: false }, partner: { slot: 1, moving: false } };
const ROLES = Object.keys(PLACES) as Role[];

/** What a role must have. `pick` lists groups of moves of which it needs one each; `species` narrows it to some, or keeps it from them. */
interface Need {
  species?: (name: string) => boolean;
  ability?: string;
  moves: string[];
  pick: string[][];
  item: string;
  evs: Partial<PokemonSet["evs"]>;
}
/** A species that can take a role, with the moves of each group it knows. */
interface Candidate {
  species: Roster;
  pick: string[][];
}
export interface SourceParts {
  needs: Record<Role, Need>;
  candidates: Record<Role, Candidate[]>;
}

const exchangeable = (dex: SourceDex, ability: string): boolean => (dex.abilities.get(ability).flags as Record<string, unknown>).failskillswap === undefined;
/** Moves that only pass the turn: they raise or heal their user. */
const waits = (m: SourceMove): boolean => m.category === "Status" && m.target === "self" && m.stallingMove !== true && m.volatileStatus === undefined && m.selfSwitch === undefined && (m.boosts !== undefined || m.heal !== undefined);

const BULKY = { hp: 32, def: 32 };

const need = (evs: Need["evs"], more: Partial<Need> = {}): Need => ({ moves: [], pick: [], item: "", evs, ...more });

/** The sets for an item that changes hands: the swapper's place holds it, or for an ability that passes its own item on the user's ally. */
function gainNeeds(dex: SourceDex, lists: ChangedSourceLists, { means, item }: Gain): Record<Role, Need> | undefined {
  const own = Object.keys(dex.items.get(item).megaStone ?? {});
  if (own.length > 0 && lists.asks_the_item.includes(means)) return undefined;
  // A stone does nothing for another species, and its own species cannot lose it.
  const species = own.length === 0 ? {} : { species: (name: string) => own.includes(name) };
  const other = own.length === 0 ? {} : { species: (name: string) => !own.includes(name) };
  const needs: Record<Role, Need> = { user: need({ hp: 32, spe: 32 }, species), ally: need(BULKY), swapper: need(BULKY, { ...other, item }), partner: need(BULKY) };
  const { striking, struck, ally } = lists.gain_abilities;
  if (lists.gain_moves.includes(means)) needs.user.moves = [means];
  if (struck.includes(means)) needs.swapper.pick = [lists.contact_moves];
  if (striking.includes(means)) needs.user.pick = [lists.striking_moves];
  if (ally.includes(means)) {
    const [spent = "", type] = Object.entries(lists.spent_items)[0] ?? [];
    needs.user = { ...needs.user, item: spent, pick: [lists.striking_moves.filter((m) => dex.moves.get(m).type === type)] };
    needs.ally = need(BULKY, { ...other, ability: means, item });
    needs.swapper = need(BULKY);
  } else if (!lists.gain_moves.includes(means)) needs.user.ability = means;
  return needs;
}

const REFUSED = ["failinstruct", "charge", "recharge"];
/** The sets for a user that moves twice in a turn; undefined when the guard does not stop the second move, or the move is not used again. */
function againNeeds(dex: SourceDex, lists: ChangedSourceLists, change: Again): Record<Role, Need> | undefined {
  const move = dex.moves.get(change.move);
  const needs: Record<Role, Need> = { user: need({ hp: 32, spe: 32 }, { moves: [change.move] }), ally: need({ hp: 32 }), swapper: need({ hp: 32, def: 32 }), partner: need(BULKY, { moves: change.guard === "" ? [] : [change.guard] }) };
  if (change.by === "bounced") {
    if (lists.guards_of_priority.includes(change.guard) || lists.guards_of_damage.includes(change.guard)) return undefined;
    needs.ally = need({ hp: 32 }, { ability: change.ability, pick: [lists.exchange_moves] });
    needs.swapper.pick = [lists.bounced_moves];
    return needs;
  }
  // A move that is refused shows that alone: with a guard or an item it would show the same.
  if (REFUSED.some((f) => move.flags[f] !== undefined) && (change.guard !== "" || change.item !== "")) return undefined;
  if (change.guard !== "" && (move.target === "self" || (lists.guards_of_priority.includes(change.guard) && move.priority <= 0) || (lists.guards_of_spread.includes(change.guard) && !move.target.startsWith("allAdjacent")))) return undefined;
  needs.user.item = change.item;
  needs.ally.pick = [lists.repeating_moves];
  return needs;
}

/** What the four sets of a way need, and the species that have it; undefined when no species of the format can take one of the parts. */
export function sourceParts(dex: SourceDex, lists: ChangedSourceLists, roster: readonly Roster[], change: SourceChange): SourceParts | undefined {
  const needs = change.by === "gained" ? gainNeeds(dex, lists, change) : again(change) ? againNeeds(dex, lists, change) : markedNeeds(dex, lists, change);
  if (needs === undefined) return undefined;
  const able = (role: Role): Candidate[] =>
    roster.flatMap((species): Candidate[] => {
      const wanted = needs[role];
      if (wanted.species?.(dex.species.get(species.id).name) === false) return [];
      // Who takes no part in an exchange may have an ability that refuses one.
      const fixed = again(change) && role === "partner";
      if (wanted.ability === undefined ? !fixed && !species.abilities.some((a) => exchangeable(dex, a)) : !species.abilities.includes(wanted.ability)) return [];
      if (!wanted.moves.every((m) => species.moves.includes(m))) return [];
      if (change.by === "retyped" && role === "user") {
        const { types } = dex.species.get(species.id);
        if (!types.includes(change.type) || types.every((t) => t === dex.moves.get(change.move).type)) return [];
      }
      const pick = wanted.pick.map((group) => group.filter((m) => species.moves.includes(m) && !wanted.moves.includes(m)));
      return pick.some((group) => group.length === 0) ? [] : [{ species, pick }];
    });
  const candidates = { user: able("user"), ally: able("ally"), swapper: able("swapper"), partner: able("partner") };
  // A team holds one Pokemon of a species, so two roles of one side that only the same species can take make no team.
  const apart = (a: Role, b: Role): boolean => new Set([...candidates[a], ...candidates[b]].map((c) => dex.species.get(c.species.id).num)).size > 1;
  return ROLES.some((role) => candidates[role].length === 0) || !apart("user", "ally") || !apart("swapper", "partner") ? undefined : { needs, candidates };
}

/** The sets for a mark of the move in use; undefined when the shield would end what the move asks for. */
function markedNeeds(dex: SourceDex, lists: ChangedSourceLists, change: Marked): Record<Role, Need> | undefined {
  const move = dex.moves.get(change.move);
  const needs: Record<Role, Need> = {
    user: need({ hp: 32, spe: 32 }, { moves: [change.move] }),
    ally: need(BULKY),
    swapper: need(BULKY, { pick: [lists.exchange_moves] }),
    partner: need(BULKY, { ability: change.ability }),
  };
  if (change.by === "received") {
    const [first = "", second = first] = lists.status_items;
    needs.user.evs = { hp: 32, [move.category === "Physical" ? "atk" : "spa"]: 32 };
    needs.ally = need({}, { ability: change.gained });
    needs.swapper.item = first;
    needs.partner.item = second;
  } else {
    const terrain = lists.start_fields[change.move];
    if (terrain !== undefined && change.by !== "given") {
      // A shield that is a terrain itself would end the one the move asks for.
      if (dex.moves.get(change.shield).terrain !== undefined && change.shield !== terrain) return undefined;
      needs[change.by === "retyped" ? "partner" : "ally"].moves = [terrain];
    }
    if (change.by === "retyped") {
      needs.ally = need(BULKY, { ability: change.ability, pick: [lists.exchange_moves] });
      needs.swapper = need(BULKY, { moves: [change.shield] });
      delete needs.partner.ability;
    } else if (change.by === "refreshed") {
      needs.user = need({ hp: 32, spe: 32 }, { ability: change.ability, moves: [change.move], pick: [lists.striking_moves.filter((m) => m !== change.move && dex.moves.get(m).type === change.type)] });
      needs.partner = need(BULKY, { moves: [change.shield] });
    } else needs.swapper.moves = [change.shield];
    const answered = change.by === "given" ? undefined : lists.answering_moves[change.move];
    if (answered !== undefined) needs[attacker(change)].pick.push(answered);
    // A guard of the same priority has to come before the move, so its user is the faster one.
    if (change.by !== "given" && dex.moves.get(change.shield).priority === move.priority) {
      needs.user.evs = BULKY;
      needs[change.by === "retyped" ? "swapper" : "partner"].evs = { hp: 32, spe: 32 };
    }
    if (move.stallingMove === true) for (const role of ["swapper", "partner"] as const) needs[role].pick.push(lists.contact_moves);
  }
  return needs;
}

/** The foe with free hands in the turn of the move: it attacks the user when the move asks for a target that is about to. */
const attacker = (change: SourceChange): Role => (change.by === "retyped" ? "partner" : "swapper");
/** Whether the user has to come in as it gets the ability: its move works only as the first one. */
const entering = (lists: ChangedSourceLists, change: SourceChange): boolean => change.by === "retyped" && lists.first_moves.includes(change.move);

/** The species of the vocabulary a set can be built of: a forme that only a battle brings has no set of its own. */
export const buildable = (dex: SourceDex, roster: readonly Roster[]): Roster[] => roster.filter((s) => dex.species.get(s.id).isMega !== true && dex.species.get(s.id).battleOnly === undefined);

/** One set for a role, drawn: the moves it needs, then ones that only wait. */
export function sourceSet(dex: SourceDex, parts: SourceParts, role: Role, draw: (n: number) => number): PokemonSet {
  const one = <T>(of: readonly T[]): T => of[draw(of.length)] as T;
  const need = parts.needs[role];
  const { species, pick } = one(parts.candidates[role]);
  const moves = new Set([...need.moves, ...pick.map(one)]);
  for (const from of [species.moves.filter((m) => waits(dex.moves.get(m))), species.moves]) {
    for (let left = from.filter((m) => !moves.has(m)); moves.size < 4 && left.length > 0; left = left.filter((m) => !moves.has(m))) moves.add(one(left));
  }
  const stats = (value: number): PokemonSet["evs"] => ({ hp: value, atk: value, def: value, spa: value, spd: value, spe: value });
  const { name, baseSpecies } = dex.species.get(species.id);
  const free = species.abilities.filter((a) => exchangeable(dex, a));
  const ability = need.ability ?? one(free.length > 0 ? free : species.abilities);
  // The public lines call a Pokemon without a name of its own by its base species.
  return { name: baseSpecies, species: name, item: need.item, ability, moves: [...moves], nature: "Hardy", gender: "", evs: { ...stats(0), ...need.evs }, ivs: stats(31), level: 50 };
}

/** What a role plays in a turn, and whom it aims at. */
interface Wish {
  /** Comes in for the one in its place. */
  enters?: true;
  move: (id: string) => boolean;
  at?: Role;
}

/** The plan of a turn. An ability goes from one holder to the next once per turn, so the numbers of the turns count the exchanges. */
function wishes(dex: SourceDex, lists: ChangedSourceLists, change: SourceChange, turn: number): Partial<Record<Role, Wish>> {
  const play = (id: string, at?: Role): Wish => ({ move: (m) => m === id, ...(at === undefined ? {} : { at }) });
  const swap = (at: Role): Wish => ({ move: (m) => lists.exchange_moves.includes(m), at });
  if (change.by === "gained") {
    // The item changes hands in the first turn; what it changes shows in the free turns after it.
    if (lists.gain_moves.includes(change.means)) return { user: play(change.means, "swapper") };
    const strike = { move: (m: string) => lists.striking_moves.includes(m) };
    if (lists.gain_abilities.struck.includes(change.means)) return { swapper: { move: (m) => lists.contact_moves.includes(m), at: "user" } };
    if (lists.gain_abilities.striking.includes(change.means)) return { user: { ...strike, at: "swapper" } };
    return { user: { move: (m) => strike.move(m) && Object.values(lists.spent_items).includes(dex.moves.get(m).type) } };
  }
  if (change.by === "repeated") {
    // A guard fails when it is used twice in a row.
    const guard = change.guard === "" || turn % 2 === 0 ? {} : { partner: play(change.guard) };
    return { user: play(change.move, change.guard === "" ? "swapper" : "partner"), ally: { move: (m) => lists.repeating_moves.includes(m), at: "user" }, ...guard };
  }
  if (change.by === "bounced") {
    if (turn === 1) return { ally: swap("user") };
    if (turn % 2 === 1) return {};
    return { user: play(change.move), swapper: { move: (m) => lists.bounced_moves.includes(m) }, partner: play(change.guard) };
  }
  const answered = "type" in change ? lists.answering_moves[change.move] : undefined;
  const use = answered === undefined ? { user: play(change.move) } : { user: play(change.move, attacker(change)), [attacker(change)]: { move: (m: string) => answered.includes(m), at: "user" as const } };
  if (change.by === "refreshed") {
    // The first pass starts at the first move; after it the ability is spent, and two exchanges come before the first move too.
    const phase = (turn + 1) % 6;
    const field = lists.start_fields[change.move];
    const standing = dex.moves.get(change.shield).terrain !== undefined;
    if (phase === 2) return { user: { move: (m) => m !== change.move && lists.striking_moves.includes(m) && dex.moves.get(m).type === change.type } };
    if (phase === 5) return { ...use, ...(standing ? {} : { partner: play(change.shield) }) };
    return { swapper: swap("user"), ...(phase === 4 && field !== undefined ? { ally: play(field) } : {}), ...(phase === 4 && standing ? { partner: play(change.shield) } : {}) };
  }
  if (change.by === "retyped") {
    const field = lists.start_fields[change.move];
    const brief = oneTurn(dex, lists, change);
    // The user waits in the turn of the exchange, before it: any move after it would spend the ability.
    if (turn === 2) return { ally: swap("user"), ...(entering(lists, change) ? { user: { move: () => false, enters: true } } : {}) };
    if (turn === 1) return { ...(brief ? {} : { swapper: play(change.shield) }), ...(field === undefined ? {} : { partner: play(field) }) };
    return { ...use, ...(brief ? { swapper: play(change.shield) } : {}) };
  }
  if (turn === 1) return { swapper: swap("partner") };
  if (turn === 2) return { swapper: swap("user") };
  if (change.by === "received") return { user: play(change.move) };
  if (turn === 3) return { swapper: play(change.shield) };
  if (dex.moves.get(change.move).stallingMove === true) {
    // A guard fails when it is used twice in a row.
    if (turn % 2 === 1) return { swapper: play(change.shield) };
    const strike: Wish = { move: (m) => lists.contact_moves.includes(m), at: "user" };
    return { user: play(change.move), swapper: strike, partner: strike };
  }
  return { user: play(change.move, "swapper"), ...(oneTurn(dex, lists, change) || turn % 4 === 3 ? { swapper: play(change.shield) } : {}) };
}

/** Whether the way's shield stands for one turn only: it is put up in the turn of the move. */
const oneTurn = (dex: SourceDex, lists: ChangedSourceLists, change: SourceChange): boolean => "shield" in change && lists.start_shields.includes(change.shield) && dex.moves.get(change.shield).terrain === undefined;

/** One of four turns is played at random, once the plan has had its first pass; after an item changed hands, half of them. */
const FREE = { turns: 4, after: 4 };
const FREE_WITH_ITEM = { turns: 2, after: 1 };

/** The player of one side: it follows the plan, waits where the plan asks nothing, and draws among equally good choices. */
export function sourceActor(dex: SourceDex, lists: ChangedSourceLists, change: SourceChange, moving: boolean, species: readonly [string, string], draw: (n: number) => number): Actor {
  const free = change.by === "gained" ? FREE_WITH_ITEM : FREE;
  let turn = 0;
  return (request) => {
    const legal = request.legal as { choices: readonly string[]; pending: readonly string[] };
    const all = legal.choices.length > 0 ? legal.choices : legal.pending;
    const pick = (of: readonly string[]): string => of[draw(of.length)] as string;
    const body = request.request as unknown as { teamPreview?: boolean; active?: ({ moves: { id: string }[] } | null)[]; side: { pokemon: { ident: string }[] } };
    if (body.teamPreview === true) return pick(all.filter((c) => c.startsWith(moving && entering(lists, change) ? "team 321" : "team 12")));
    if (body.active === undefined) return pick(all);
    turn += 1;
    if (turn > free.after && draw(free.turns) === 0) return pick(all);
    const plan = wishes(dex, lists, change, turn);
    const points = (action: string, slot: number): number => {
      const [verb, nth, target = ""] = action.split(" ");
      const wanted = plan[ROLES.find((r) => PLACES[r].slot === slot && PLACES[r].moving === moving) as Role];
      if (verb === "switch" && wanted?.enters === true && body.side.pokemon[Number(nth) - 1]?.ident.endsWith(`: ${species[slot]}`) === true) return 19;
      const id = verb === "move" ? body.active?.[slot]?.moves[Number(nth) - 1]?.id : undefined;
      if (id === undefined) return 0;
      const here = body.side.pokemon[slot]?.ident.endsWith(`: ${species[slot]}`) === true;
      const wish = here ? wanted : undefined;
      const aim = wish?.at === undefined ? undefined : PLACES[wish.at];
      const ally = target.startsWith("-");
      const right = aim === undefined ? !ally : target === "" || target === `${aim.moving === moving ? "-" : ""}${aim.slot + 1}`;
      const m = dex.moves.get(id);
      const idle = ally ? 0 : waits(m) ? 4 : m.category === "Status" && m.stallingMove !== true ? 2 : 1;
      return (here ? 10 : 1) + (wish?.move(id) === true && right ? 9 : idle);
    };
    const scored = all.map((choice) => ({ choice, sum: choice.split(", ").reduce((sum, action, slot) => sum + points(action, slot), 0) }));
    const best = Math.max(...scored.map((s) => s.sum));
    return pick(scored.filter((s) => s.sum === best).map((s) => s.choice));
  };
}

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");

/**
 * Whether the battle reached its way, read from the public lines. Given: the user used the move with the ability passed on to it and the
 * shield up, and for a guard a foe's move met it. Retyped and refreshed: the same, and the user changed its type in that use. Received: its
 * move knocked out its ally, and it took that ally's ability before the move ended.
 */
export function readSourceReached(dex: SourceDex, lists: ChangedSourceLists, trace: BattleTrace, change: SourceChange, seat: Seat): boolean {
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const place = (ident: string): string => ident.slice(0, 3);
  const user = `${seat}a`;
  if (change.by === "gained") return readGain(trace, change, user);
  if (again(change)) return readAgain(dex, lists, trace, change, user, other);
  const guard = dex.moves.get(change.move).stallingMove === true;
  const shield = "shield" in change ? change.shield : undefined;
  const brief = oneTurn(dex, lists, change);
  const seen = new Set<string>();
  // Who holds the ability, and whether the user got it by an exchange.
  let bearer = change.by === "refreshed" ? user : `${change.by === "retyped" ? seat : other}b`;
  let passed = false;
  let up = false;
  let using = false;
  for (const line of trace.steps.flatMap((s) => s.channels.p1)) {
    const [, kind = "", ident = "", raw = "", ...rest] = line.split("|");
    const what = toId(raw.replace(/^move: /, ""));
    if (kind === "switch" || kind === "drag") {
      // Who comes in later brings an ability of its own.
      if (seen.has(place(ident)) && (place(ident) === bearer || (place(ident) === user && (passed || !entering(lists, change))))) return false;
      seen.add(place(ident));
    } else if (kind === "turn") {
      using = false;
      if (brief) up = false;
    } else if (kind === "-activate" && lists.exchange_moves.includes(what)) {
      const pair = [place(ident), place(rest.find((r) => r.startsWith("[of] "))?.slice(5) ?? "")];
      if (pair.includes(bearer)) {
        bearer = pair.find((p) => p !== bearer) as string;
        passed = bearer === user;
      }
    } else if (shield !== undefined && ident.startsWith(other) && what === shield && /^-(start|sidestart|singleturn)$/.test(kind)) up = true;
    else if (shield !== undefined && ident.startsWith(other) && what === shield && /^-(end|sideend)$/.test(kind)) up = false;
    else if (kind === "-fieldstart") up = brief ? up : toId(ident.replace(/^move: /, "")) === shield;
    else if (kind === "move") {
      const own = place(ident) === user;
      // A guard stands on while the foes move.
      if (own || !guard) using = own && what === change.move && passed && (shield === undefined || up);
      if (using && own && change.by === "given" && !guard) return true;
      // Any other move of the user spends an ability that acts once.
      if (own && !using && change.by !== "given") passed = passed && change.by === "received";
    } else if (using && place(ident) === user) {
      if (change.by === "given" && kind === "-activate" && what === "protect") return true;
      if ((change.by === "retyped" || change.by === "refreshed") && kind === "-start" && what === "typechange") return true;
      if (change.by === "received" && kind === "-ability" && what === change.gained && rest.some((r) => toId(r) === `fromability${change.ability}`)) return true;
    }
  }
  return false;
}

/** An item was gained when a line gives it to the user by the way's means and the user is asked for another turn with it. */
function readGain(trace: BattleTrace, change: Gain, user: string): boolean {
  let holds = false;
  for (const line of trace.steps.flatMap((s) => s.channels.p1)) {
    const [, kind = "", ident = "", raw = "", ...rest] = line.split("|");
    const own = ident.startsWith(user);
    const of = rest.find((r) => r.startsWith("[of] "))?.slice(5) ?? "";
    if (kind === "turn" && holds) return true;
    if (kind === "-activate" && toId(raw.replace(/^ability: /, "")) === change.means && toId(rest[0] ?? "") === change.item && of.startsWith(user)) holds = true;
    else if (own && kind === "-item" && toId(raw) === change.item && rest.some((r) => toId(r.replace(/^\[from\] (move|ability): /, "")) === change.means)) holds = true;
    else if ((own && (kind === "switch" || kind === "drag" || kind === "faint")) || (own && kind === "-enditem")) holds = false;
  }
  return false;
}

/**
 * A second move in one turn: the user's own move came first, then the repeated or the bounced one, and the guard of a foe stopped that. For a
 * rampage the first use must have got through, or nothing had begun. A move that is refused is reached when the ally asked for it.
 */
function readAgain(dex: SourceDex, lists: ChangedSourceLists, trace: BattleTrace, change: Again, user: string, other: Seat): boolean {
  const refused = REFUSED.some((f) => dex.moves.get(change.move).flags[f] !== undefined);
  const rampage = lists.rampages.includes(change.move);
  let used = false;
  let stopped = false;
  let asked = false;
  let second = false;
  for (const line of trace.steps.flatMap((s) => s.channels.p1)) {
    const [, kind = "", ident = "", raw = "", target = "", ...rest] = line.split("|");
    const what = toId(raw.replace(/^move: /, ""));
    if (kind === "turn") used = stopped = asked = second = false;
    else if (kind === "move" && ident.startsWith(user)) {
      const back = change.by === "bounced" ? used && rest.some((r) => toId(r) === `fromability${change.ability}`) : asked && what === change.move;
      second = back && !(rampage && stopped);
      if (second && change.guard === "") return true;
      if (!back) used = what === change.move;
    } else if (kind === "move") {
      second = false;
      if (change.by === "repeated" && used && lists.repeating_moves.includes(what) && (target.startsWith(user) || target === "")) {
        if (refused) return true;
        asked = true;
      }
    } else if (kind === "-activate" && ident.startsWith(other) && (what === "protect" || what === change.guard)) {
      if (second) return true;
      stopped = true;
    }
  }
  return false;
}
