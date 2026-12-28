// The engine-backed trapping check of the opponent belief (ADR-025 section 3, ticket #1127; asked by ADR-026 N-I).
//
// The player's own move request carries `trapped` and `maybeTrapped` for its active Pokemon, and both are player
// evidence about the opponent's abilities. What the engine shows (read from the pinned source, and decided by the
// scenario below, never by a rule written here): for the last living active, `trapped: true` only for a trap that
// is not hidden and `maybeTrapped` when a foe's species lists a trapping ability (the engine's loop compares an
// ability's display name with the holder's ability id, so it never skips the held slot and the flag is the species',
// whichever ability the foe holds); for an earlier active, `trapped: true` whenever any trap works on it, a foe's
// hidden trap included. This module is the port the belief reads
// (`TrappingCheck` of `packages/opponent-model`, declared structurally here because the bridge does not import the
// model): for a candidate foe (the species it is shown as and an ability) it starts a scenario battle of the pinned
// engine in which the player's own side is the real one (the own team as brought, in the request's order, its items,
// abilities, formes and fainted Pokemon as the request shows them) and both foe actives are the candidate, runs the
// engine's own turn rollover and reads the flags of the own request that the engine makes. Per query, memoised per
// candidate.
//
// A caller can let the check leave out scenarios that can only say "nothing" (`leave_out`, `trap-effects.ts`; off by default). When the
// request showed no flag at all, "shows nothing" and "cannot say" are the same answer, so a scenario matters only if it can raise a flag.
// It is left out when nothing of the own side and nothing of the candidate (its ability and item, every ability its species lists) takes
// part in trapping or can change what does, by the engine's own data, and no own Pokemon holds an ability or item it got in the battle.
//
// Soundness: the belief applies the answer as a hard constraint, so the check declines (the candidate then shows
// what was observed, which constrains nothing) whenever the scenario could differ from the real battle in a way that
// matters. It returns null, for no information at all, when the request is not a move request, a field condition is
// in play (Gravity, Magic Room and the like change who is grounded), the own team cannot be matched to the request,
// or no own active carries information. An own active is informative only when its request says no `trapped: true`
// (a Mean Look, a locked move or a recharge raise it of their own, and the reader does not show every such volatile,
// so the flag has causes the scenario does not hold) and the reader shows it with no volatile (Magnet Rise and Ingrain
// change who is grounded). A candidate is declined when the scenario cannot be built or a switch-in effect of the start changed
// an ability or item that the request or the candidate declares.

import type { PublicState } from "@areneon/public-state";
import type { EngineRequest } from "@areneon/schema/types/v1/engine-request.ts";
import { type Engine, type PokemonSet, defaultIvs } from "./engine.ts";
import { startScenario } from "./mechanics-scenario.ts";
import type { TeamVocabulary } from "./team-vocabulary.ts";
import type { WBattle, WMon, WSide } from "./world-engine.ts";
import { toId } from "./world-engine.ts";
import { settleFaints } from "./engine-faints.ts";
import { type LeaveOut, TrapEffectsError } from "./trap-effects.ts";

/** Bumped when the check changes how it builds the scenario or reads a flag. */
export const TRAPPING_CHECK_FORMAT = 1;

/** What an own active shows of the trapping flags: 0 nothing, 1 `maybeTrapped`, 2 `trapped: true`. */
export type TrapLevel = 0 | 1 | 2;

export interface TrapCandidate {
  readonly species: string;
  readonly ability: string;
  readonly item: string | null;
}

/** Structurally the opponent model's `TrappingCheck`. */
export interface TrappingCheckPort {
  readonly observed: readonly TrapLevel[];
  shows(candidate: TrapCandidate): readonly TrapLevel[];
  /** Play the scenarios this check left out; one that shows a flag throws. Returns how many there were. */
  replay(): number;
}

export interface TrappingCheckContext {
  readonly engine: Engine;
  readonly vocabulary: TeamVocabulary;
  /** The scenario format id (`checkScenario`). */
  readonly scenario_id: string;
  /** What scenarios already played have shown, kept by a caller across the requests of a game. Never changes an answer: the key is everything a scenario is built from. */
  readonly scenarios?: ScenarioMemo;
  /** With it, scenarios that can only say "nothing" are left out. Never changes an answer. */
  readonly leave_out?: LeaveOut | undefined;
}

/** The levels a scenario showed (null when it could not say), by the own side and the candidate it was built from. */
export type ScenarioMemo = Map<string, readonly TrapLevel[] | null>;

export interface TrappingCheckInput {
  /** The player's own move request, as the engine sent it. */
  readonly request: EngineRequest;
  /** The player's own team as brought. */
  readonly team: readonly Readonly<PokemonSet>[];
  /** The shared reader's state at the request (own volatiles and field conditions only). */
  readonly state: PublicState;
}

const SEATS = ["p1", "p2"] as const;
const SHOWN_GENDER = /, ([MF])(?:,|$)/;

export function createTrappingCheck(context: TrappingCheckContext, input: TrappingCheckInput): TrappingCheckPort | null {
  const { engine, vocabulary, scenario_id, scenarios, leave_out } = context;
  const { request, team, state } = input;
  if (request.active === undefined || request.wait === true || request.teamPreview === true || request.forceSwitch !== undefined) return null;
  if (state.field_conditions.length > 0) return null;
  const seat = SEATS.indexOf(request.side.id as "p1" | "p2");
  if (seat < 0 || request.side.id !== state.player) return null;
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(vocabulary.format_id).mod);
  const roster = new Map(vocabulary.roster.map((r) => [r.id, r]));

  // The own side from the request, as the world builder reads it.
  const used = new Set<PokemonSet>();
  const ownSets: PokemonSet[] = [];
  // Whether every own Pokemon has the ability it was brought with or its shown forme's, and the item it was brought with or none.
  let ownKept = true;
  for (const entry of request.side.pokemon) {
    const name = entry.ident.slice(entry.ident.indexOf(": ") + 2);
    const matches = team.filter((set) => (set.name === "" ? set.species : set.name) === name);
    if (matches.length !== 1 || used.has(matches[0] as PokemonSet)) return null;
    used.add(matches[0] as PokemonSet);
    const set = structuredClone(matches[0] as PokemonSet) as PokemonSet;
    const gender = SHOWN_GENDER.exec(entry.details)?.[1] ?? "";
    if (gender !== "") set.gender = gender;
    // The request's item and ability are the current ones (an item knocked off or a Trace is in the request).
    set.item = entry.item === "" ? "" : dex.items.get(entry.item).name;
    const ability = entry.ability ?? entry.baseAbility;
    set.ability = dex.abilities.get(ability).name;
    const brought = matches[0] as PokemonSet;
    const { abilities } = dex.species.get(entry.details.split(",")[0] as string) as unknown as { abilities: Record<string, string> };
    ownKept &&= [brought.ability, ...Object.values(abilities)].some((name) => toId(name) === toId(set.ability)) && (set.item === "" || toId(brought.item) === toId(set.item));
    ownSets.push(set);
  }
  if (ownSets.length === 0) return null;

  // The own actives whose flags carry information.
  const indices: number[] = [];
  const observed: TrapLevel[] = [];
  request.active.forEach((slot, index) => {
    const entry = request.side.pokemon[index];
    // A request that says `trapped: true` has an own cause the scenario may not hold (the reader does not show every volatile of a lock or a recharge): no information.
    if (entry === undefined || entry.active !== true || entry.condition === "0 fnt" || slot.trapped === true) return;
    const name = entry.ident.slice(entry.ident.indexOf(": ") + 2);
    const shown = state.own.roster.find((mon) => mon.name === name);
    if (shown === undefined || shown.volatiles.length > 0 || shown.fainted) return;
    indices.push(index);
    observed.push(slot.maybeTrapped === true ? 1 : 0);
  });
  if (indices.length === 0) return null;

  const clear = leave_out?.clear;
  // No flag was seen, and nothing of the own side can take part: only a candidate that can may say more.
  const quiet =
    clear !== undefined &&
    ownKept &&
    observed.every((level) => level === 0) &&
    ownSets.every((set) => clear("abilities", toId(set.ability)) && (set.item === "" || clear("items", toId(set.item))) && set.moves.every((move) => clear("moves", toId(move))));
  const silent = ({ species, ability, item }: TrapCandidate): boolean => {
    if (!quiet || !roster.has(species) || !clear("abilities", ability) || (item !== null && !clear("items", item))) return false;
    const { abilities } = dex.species.get(species) as unknown as { abilities: Record<string, string> };
    return Object.values(abilities).every((name) => clear("abilities", toId(name)));
  };
  const leftOut: TrapCandidate[] = [];
  /** The scenario of a candidate that was to be left out: it must show no flag, as the engine's data say. */
  const confirm = (candidate: TrapCandidate, { counts }: LeaveOut): void => {
    counts.replayed += 1;
    if (scenario(candidate)?.some((level) => level !== 0) === true) throw new TrapEffectsError("a scenario that was to be left out showed a trapping flag");
  };
  /** The answer for a candidate that cannot take part; its first scenario on this engine is played. */
  const unheard = (candidate: TrapCandidate, key: string, rule: LeaveOut): readonly TrapLevel[] => {
    const name = `${scenario_id}|${key}`;
    if (rule.confirmed.has(name)) {
      rule.counts.skipped += 1;
      leftOut.push(candidate);
    } else {
      confirm(candidate, rule);
      rule.confirmed.add(name);
    }
    return observed;
  };

  const memo = new Map<string, readonly TrapLevel[]>();
  // Everything of the request, the team and the state that `scenario` reads.
  let ownSide: string | undefined;
  const ownSideOf = (): string => (ownSide ??= JSON.stringify([seat, indices, ownSets, request.side.pokemon.map((entry) => [entry.condition === "0 fnt", entry.details.split(",")[0]])]));
  const played = (candidate: TrapCandidate, key: string): readonly TrapLevel[] | null => {
    if (scenarios === undefined) return scenario(candidate);
    const whole = `${key}|${ownSideOf()}`;
    let levels = scenarios.get(whole);
    if (levels === undefined) scenarios.set(whole, (levels = scenario(candidate)));
    return levels;
  };

  /** The levels the own actives show with this candidate as both foes, or null when the scenario cannot say. */
  function scenario(candidate: TrapCandidate): readonly TrapLevel[] | null {
    const entry = roster.get(candidate.species);
    const nature = vocabulary.natures[0];
    if (entry === undefined || nature === undefined) return null;
    const foe: PokemonSet = {
      name: "",
      species: dex.species.get(candidate.species).name,
      item: candidate.item === null ? "" : dex.items.get(candidate.item).name,
      ability: dex.abilities.get(candidate.ability).name,
      moves: [dex.moves.get(entry.moves[0] as string).name],
      nature: nature.name,
      gender: "",
      evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
      ivs: defaultIvs(),
      level: vocabulary.rules.adjust_level,
    };
    const teams = { p1: [] as PokemonSet[], p2: [] as PokemonSet[] };
    teams[SEATS[seat] as "p1" | "p2"] = ownSets.map((set) => structuredClone(set) as PokemonSet);
    teams[SEATS[1 - seat] as "p1" | "p2"] = ownSets.map(() => structuredClone(foe) as PokemonSet);
    let battle: WBattle;
    try {
      battle = startScenario(engine, scenario_id, teams) as unknown as WBattle;
    } catch {
      return null;
    }
    const side = battle.sides[seat] as WSide;
    if (side.pokemon.length !== ownSets.length) return null;
    // A switch-in effect of the start (Trace, Neutralizing Gas, an item that swaps) may have changed an ability or item that the request or the candidate declares: the scenario is then not the real state.
    const declared = [...ownSets, ...ownSets.map(() => foe)];
    const present = [...side.pokemon, ...(battle.sides[1 - seat] as WSide).pokemon];
    if (present.some((mon, k) => toId(mon.ability) !== toId((declared[k] as PokemonSet).ability) || toId(mon.item) !== toId((declared[k] as PokemonSet).item))) return null;
    // The own formes (a Mega Evolution that has happened) and the fainted Pokemon, as the request shows them.
    const down: WMon[] = [];
    for (const [index, entry] of request.side.pokemon.entries()) {
      const mon = side.pokemon[index] as WMon;
      if (entry.condition === "0 fnt") {
        down.push(mon);
        continue;
      }
      const shown = toId(entry.details.split(",")[0] as string);
      if (mon.species.id === shown) continue;
      if ((dex.species.get(shown) as { isMega?: boolean }).isMega === true) battle.actions.runMegaEvo(mon);
      else mon.formeChange(shown, null, true);
      if (mon.species.id !== shown) return null;
    }
    // A Mega Evolution re-runs the Mega forme's ability on arrival (Trace copies a foe's ability again, here the candidate's): the own Pokemon then holds
    // another ability than the request shows (Meowstic-F-Mega traces Shadow Tag in the scenario and is immune to it), so the scenario is not the real state.
    for (const [index, entry] of request.side.pokemon.entries()) {
      if (entry.condition !== "0 fnt" && toId((side.pokemon[index] as WMon).ability) !== toId((ownSets[index] as PokemonSet).ability)) return null;
    }
    for (const mon of down) mon.faint();
    if (down.length > 0) settleFaints(battle);
    if (battle.ended) return null;
    battle.endTurn();
    const made = side.activeRequest as { active?: { trapped?: boolean; maybeTrapped?: boolean }[] } | null | undefined;
    if (made?.active === undefined) return null;
    const levels: TrapLevel[] = [];
    for (const index of indices) {
      const slot = made.active[index];
      if (slot === undefined) return null;
      levels.push(slot.trapped === true ? 2 : slot.maybeTrapped === true ? 1 : 0);
    }
    return levels;
  }

  return {
    observed,
    shows(candidate) {
      const key = `${candidate.species}|${candidate.ability}|${candidate.item ?? ""}`;
      let hit = memo.get(key);
      if (hit === undefined) {
        // A candidate the scenario cannot judge shows what was observed: it constrains nothing.
        hit = leave_out !== undefined && silent(candidate) ? unheard(candidate, key, leave_out) : (played(candidate, key) ?? observed);
        memo.set(key, hit);
      }
      return hit;
    },
    replay() {
      const again = leftOut.splice(0);
      for (const candidate of again) confirm(candidate, leave_out as LeaveOut);
      if (leave_out !== undefined) leave_out.counts.skipped -= again.length;
      return again.length;
    },
  };
}
