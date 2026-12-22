// `probe-damage-sheet/1`: the rows of `probe-damage/1` with the opponent's real sheet in an open-sheet game.
//
// One id serves a whole run. In a closed-sheet game the opposing sets are `probe-damage/1`'s assumed ones, so the rows are the same bytes and
// only the set's name and hash differ. In an open-sheet game they are read from the sheet in the player's own channel (`sheet-assumed-set.ts`).
// Which of the two is decided by that sheet alone: nothing here takes a team, a format or a flag that could say otherwise.
//
// A Pokemon without a set has `unsupported` rows (`query_kind`) and is counted by its cause (`FeatureMemo.sheet`): it is transformed, it is an
// Illusion twin the sheet does not list, no legal set holds what is known, or its shown status is one its ability blocks (the ability it was built
// with is then not the one in force). The request is never refused for it and no assumed set takes its place. No run config may name this set yet.
import type { PublicMon, PublicSheetMon, PublicState } from "@areneon/public-state";
import { type CandidateFeatures, createFeatureMemo, FEATURE_SET_SHEET, type FeatureConfigs, type FeatureMemo, featureSetHash, featureSetIdentity, inlineProbe, requestRowsG } from "./candidate-features.ts";
import type { Candidate } from "./choices.ts";
import type { AssumedSet } from "./damage-aware-assumed-set.ts";
import type { DamageView, Foe } from "./damage-aware-view.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import type { PlayerChannel } from "./observation.ts";
import { driveSync, type Gen, pure } from "./probe-batch.ts";
import { loadRulesSnapshot } from "./rules-load.ts";
import { type NoSetCause, sheetSetOf } from "./sheet-assumed-set.ts";

export type CandidateFeaturesSheet = Omit<CandidateFeatures, "feature_set"> & { feature_set: typeof FEATURE_SET_SHEET };

export function candidateFeaturesSheet(engine: Engine, configs: FeatureConfigs, channel: PlayerChannel, team: readonly Readonly<PokemonSet>[], candidates: readonly Pick<Candidate, "choice" | "pending">[], memo: FeatureMemo = createFeatureMemo()): CandidateFeaturesSheet {
  const inline = inlineProbe(engine, configs);
  return driveSync(candidateFeaturesSheetG(engine, inline.configs, channel, team, candidates, memo), inline.run);
}

/** `candidateFeaturesSheet` as a generator: its mechanics queries are yielded (see `probe-batch.ts`). */
export function* candidateFeaturesSheetG(engine: Engine, configs: FeatureConfigs, channel: PlayerChannel, team: readonly Readonly<PokemonSet>[], candidates: readonly Pick<Candidate, "choice" | "pending">[], memo: FeatureMemo = createFeatureMemo()): Gen<CandidateFeaturesSheet> {
  const snapshot = configs.snapshot ?? loadRulesSnapshot(engine.commit);
  const hash = featureSetHash(featureSetIdentity(engine, { ...configs, snapshot }, FEATURE_SET_SHEET));
  const rows = yield* requestRowsG(engine, { ...configs, snapshot }, channel, team, candidates, memo, (view, state) => {
    const sheet = state.opponent.sheet;
    return sheet === undefined ? view.foesOfG(state, (mon) => view.assumedForG(mon, state)) : sheetFoesG(engine, configs, view, state, sheet, memo);
  });
  return { feature_set: FEATURE_SET_SHEET, feature_set_hash: hash, rows };
}

/** The opposing actives with the sets their sheet gives, one marked `unbuildable` where it gives none. */
function* sheetFoesG(engine: Engine, configs: FeatureConfigs, view: DamageView, state: PublicState, sheet: readonly PublicSheetMon[], memo: FeatureMemo): Gen<Foe[]> {
  const counts = (memo.sheet ??= { built: 0, without: {} });
  const out: Foe[] = [];
  const letters = Object.keys(state.opponent.slots).sort();
  for (const [position, letter] of letters.entries()) {
    const index = state.opponent.slots[letter];
    const mon = index === null || index === undefined ? undefined : state.opponent.roster[index];
    if (mon === undefined || !isTarget(mon)) continue;
    // The sheet lists the team in the order of the preview, which is the roster's; an Illusion twin the reader added comes after it.
    const found = yield* setOfG(engine, configs, view, state, mon, sheet[index as number]);
    if (typeof found === "string") {
      counts.without[found] = (counts.without[found] ?? 0) + 1;
      // A row into it reads its location and nothing else (`damageRowsG`), so the parts a set would give are absent.
      out.push({ mon, loc: position + 1, unbuildable: true } as Foe);
      continue;
    }
    counts.built += 1;
    // This one alone: the view gives a Pokemon at each letter, so the other letters are left empty.
    const alone = { ...state, opponent: { ...state.opponent, slots: Object.fromEntries(letters.map((one) => [one, one === letter ? (index as number) : null])) } };
    out.push(...(yield* view.foesOfG(alone, () => pure(found))));
  }
  return out;
}

/** The Pokemon's set, or why it has none; the last cause is the engine's to say. */
function* setOfG(engine: Engine, configs: FeatureConfigs, view: DamageView, state: PublicState, mon: PublicMon, entry: PublicSheetMon | undefined): Gen<AssumedSet | NoSetCause> {
  const found = sheetSetOf({ engine, vocabulary: configs.vocabulary, config: configs.config }, mon, entry, configs.assume);
  return typeof found !== "string" && mon.status !== null && (yield* view.statusBlockedG(found, mon, state)) ? "status_blocked" : found;
}

/** Whether the Pokemon is a target, as in `probe-damage/1`: seen, with hit points left. */
const isTarget = (mon: PublicMon): boolean => !mon.fainted && mon.hp_num !== null && mon.hp_num > 0;
