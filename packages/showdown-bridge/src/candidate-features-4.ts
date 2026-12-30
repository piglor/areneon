// `probe-damage/4`: `probe-damage/1` corrected for what a Pokemon on the field is now (`shown-state.ts`), on both sides.
//
// It has the row shape of `probe-damage/1`: the damage of the own moves into the opposing actives, and nothing else. The number says that it is
// newer, not that it holds more: `probe-damage/2` and `/3` have arrays this set does not have.
//
// `probe-damage/1` prices a Pokemon by its set: an Aegislash in its blade form as if it still held its shield, an own Palafin as if it had not
// changed, a transformed Pokemon as itself. Here a form that exists only in battle is priced as that form, and a Pokemon that is transformed or
// whose types were changed has `unsupported` rows (`query_kind`), counted by cause in `FeatureMemo.unpriced`. An ability in force that the set does not
// give is declared beside the set. Every damage query asks for the steps the engine's hit loop runs before the damage (`hit_steps`): a move that
// ends the target's screens is priced without them, and a gem the attacker holds is used. Every other row is `probe-damage/1`'s, byte for byte.
import type { PublicMon, PublicState } from "@areneon/public-state";
import { type CandidateFeatures, createFeatureMemo, FEATURE_SET_4, type FeatureConfigs, type FeatureMemo, featureSetHash, featureSetIdentity, inlineProbe, requestRowsG } from "./candidate-features.ts";
import type { Candidate } from "./choices.ts";
import { type AssumedSet, AssumedSetError } from "./damage-aware-assumed-set.ts";
import { array, type DamageView, type Foe, object, type OwnSlot, text } from "./damage-aware-view.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import type { PlayerChannel } from "./observation.ts";
import { driveSync, type Gen, pure } from "./probe-batch.ts";
import { loadRulesSnapshot } from "./rules-load.ts";
import { abilityToDeclare, battleForm, givenAbility, heldFactsNow, shownFoe, type ShownFoe, type UnpricedCause, unpricedState } from "./shown-state.ts";

export type CandidateFeatures4 = Omit<CandidateFeatures, "feature_set"> & { feature_set: typeof FEATURE_SET_4 };

export function candidateFeatures4(engine: Engine, configs: FeatureConfigs, channel: PlayerChannel, team: readonly Readonly<PokemonSet>[], candidates: readonly Pick<Candidate, "choice" | "pending">[], memo: FeatureMemo = createFeatureMemo()): CandidateFeatures4 {
  const inline = inlineProbe(engine, configs);
  return driveSync(candidateFeatures4G(engine, inline.configs, channel, team, candidates, memo), inline.run);
}

/** `candidateFeatures4` as a generator: its mechanics queries are yielded (see `probe-batch.ts`). */
export function* candidateFeatures4G(engine: Engine, configs: FeatureConfigs, channel: PlayerChannel, team: readonly Readonly<PokemonSet>[], candidates: readonly Pick<Candidate, "choice" | "pending">[], memo: FeatureMemo = createFeatureMemo()): Gen<CandidateFeatures4> {
  const snapshot = configs.snapshot ?? loadRulesSnapshot(engine.commit);
  const hash = featureSetHash(featureSetIdentity(engine, { ...configs, snapshot }, FEATURE_SET_4));
  const rows = yield* requestRowsG(engine, { ...configs, snapshot }, channel, candidates, memo, {
    hit_steps: true,
    terrain_in_play: true,
    own: (view, state, body) => ownNow(engine, configs.config.format_id, view, state, body, team),
    foes: (view, state) => assumedFoesG(engine, configs.config.format_id, view, state, channel),
  });
  memo.state_rows = (memo.state_rows ?? 0) + rows.length;
  return { feature_set: FEATURE_SET_4, feature_set_hash: hash, rows };
}

/** The own actives as they are now: the set with the form shown, or no number. */
export function ownNow(engine: Engine, formatId: string, view: DamageView, state: PublicState, body: Record<string, unknown>, team: readonly Readonly<PokemonSet>[]): OwnSlot[] {
  // A form keeps its species' name in play, so a set that names the form is still found by the name the request gives.
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(formatId).mod);
  const active = Object.values(state.own.slots).flatMap((index) => (index === null ? [] : [state.own.roster[index] as PublicMon]));
  const now = team.map((set) => {
    const mon = active.find((one) => one.name !== null && [set.name, set.name === "" ? set.species : "", dex.species.get(set.species).baseSpecies].includes(one.name));
    const form = mon === undefined || unpricedState(mon) !== undefined ? null : battleForm(engine, formatId, mon);
    return form === null ? set : { ...set, species: dex.species.get(form).name };
  });
  const requested = array(object(body.side, "side").pokemon, "side.pokemon");
  return view.ownSlots(body, state, now).map((slot, index) => {
    const mon = active.find((one) => one.name === slot.name);
    if (mon === undefined) return slot;
    const cause = unpricedState(mon);
    if (cause !== undefined) return { ...slot, unpriced: cause };
    // The request states the ability our Pokemon has now.
    const set = now.find((one) => [one.name, one.name === "" ? one.species : "", dex.species.get(one.species).baseSpecies].includes(slot.name)) as PokemonSet;
    const ability = abilityToDeclare(givenAbility(engine, formatId, mon, set.ability), text(object(requested[index], "an active Pokemon").ability, "an ability"), mon.ability_suppressed);
    return ability === undefined ? slot : { ...slot, fighter: { ...slot.fighter, ability } };
  });
}

/** `probe-damage/1`'s assumed sets on the Pokemon as they are now. An ability it gained and has no more is not taken for its own. */
export const assumedFoesG = (engine: Engine, formatId: string, view: DamageView, state: PublicState, channel: PlayerChannel): Gen<Foe[]> =>
  foesNowG(engine, formatId, view, state, channel, function* ({ mon, inForce, own }) {
    const form = battleForm(engine, formatId, mon);
    try {
      return yield* view.assumedForG({ ...mon, ...(form === null ? {} : { species: form }), ability: inForce ?? own }, state);
    } catch (error) {
      // No legal set can be what the player sees, as when a berry that Unnerve keeps from being eaten would cure the shown status in the probe:
      // this Pokemon has no number, and the seat plays on.
      if (error instanceof AssumedSetError) return "no_legal_set";
      throw error;
    }
  });

/**
 * The living opposing actives in the order of their positions, each with the set `setOf` gives it (called for a Pokemon that can have a number), or
 * marked with why it has none. Like `probe-damage/1`, it leaves out a Pokemon that is no target: not seen yet, or without hit points.
 */
export function* foesNowG(engine: Engine, formatId: string, view: DamageView, state: PublicState, channel: PlayerChannel, setOf: (shown: ShownFoe, index: number) => Gen<AssumedSet | UnpricedCause>): Gen<Foe[]> {
  const out: Foe[] = [];
  const letters = Object.keys(state.opponent.slots).sort();
  const facts = heldFactsNow(engine, formatId, channel.player, channel.lines);
  for (const [position, letter] of letters.entries()) {
    const index = state.opponent.slots[letter];
    const mon = index === null || index === undefined ? undefined : state.opponent.roster[index];
    if (mon === undefined || mon.fainted) continue;
    const shown = shownFoe(facts, mon);
    const found = unpricedState(mon) ?? (yield* setOf(shown, index as number));
    if (typeof found === "string") {
      // A row into it reads its location and this cause, nothing else (`damageRowsG`), so the parts a set would give are absent.
      if (mon.hp_num !== null && mon.hp_num > 0) out.push({ mon, loc: position + 1, unpriced: found } as Foe);
      continue;
    }
    // This one alone: the view gives a Pokemon at each letter, so the other letters are left empty.
    const alone = { ...state, opponent: { ...state.opponent, slots: Object.fromEntries(letters.map((one) => [one, one === letter ? (index as number) : null])) } };
    const ability = abilityToDeclare(givenAbility(engine, formatId, mon, found.set.ability), shown.inForce, mon.ability_suppressed);
    const foes = yield* view.foesOfG(alone, () => pure(found));
    out.push(...(ability === undefined ? foes : foes.map((foe) => ({ ...foe, fighter: { ...foe.fighter, ability } }))));
  }
  return out;
}
