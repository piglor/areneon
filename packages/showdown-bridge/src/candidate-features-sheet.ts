// `probe-damage-sheet/1`: the rows of `probe-damage/4` with the opponent's real sheet in an open-sheet game.
//
// One id serves a whole run. In a closed-sheet game the opposing sets are `probe-damage/4`'s assumed ones, so the rows are the same bytes and
// only the set's name and hash differ. In an open-sheet game they are read from the sheet in the player's own channel (`sheet-assumed-set.ts`).
// Which of the two is decided by that sheet alone: nothing here takes a team, a format or a flag that could say otherwise. The own side and the
// state on the field are `probe-damage/4`'s in both.
//
// A Pokemon the sheet gives no set has `unsupported` rows (`query_kind`), counted by cause (`FeatureMemo.unpriced`): it is an Illusion twin the
// sheet does not list, no legal set holds what is known, or its shown status is one its ability blocks (the ability it was built with is then not
// the one in force). The request is never refused for it and no assumed set takes its place. A sheet the reader could not take at all refuses
// every request of the game.
import type { PublicMon, PublicSheetMon, PublicState } from "@areneon/public-state";
import { type CandidateFeatures, createFeatureMemo, FEATURE_SET_SHEET, FeatureBuildError, type FeatureConfigs, type FeatureMemo, featureSetHash, featureSetIdentity, inlineProbe, requestRowsG } from "./candidate-features.ts";
import { assumedFoesG, foesNowG, ownNow } from "./candidate-features-4.ts";
import type { Candidate } from "./choices.ts";
import type { AssumedSet } from "./damage-aware-assumed-set.ts";
import type { DamageView } from "./damage-aware-view.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import type { PlayerChannel } from "./observation.ts";
import { driveSync, type Gen } from "./probe-batch.ts";
import { loadRulesSnapshot } from "./rules-load.ts";
import { sheetSetOf } from "./sheet-assumed-set.ts";
import { abilityToDeclare, givenAbility, type ShownAbility, type UnpricedCause } from "./shown-state.ts";

export type CandidateFeaturesSheet = Omit<CandidateFeatures, "feature_set"> & { feature_set: typeof FEATURE_SET_SHEET };

export function candidateFeaturesSheet(engine: Engine, configs: FeatureConfigs, channel: PlayerChannel, team: readonly Readonly<PokemonSet>[], candidates: readonly Pick<Candidate, "choice" | "pending">[], memo: FeatureMemo = createFeatureMemo()): CandidateFeaturesSheet {
  const inline = inlineProbe(engine, configs);
  return driveSync(candidateFeaturesSheetG(engine, inline.configs, channel, team, candidates, memo), inline.run);
}

/** `candidateFeaturesSheet` as a generator: its mechanics queries are yielded (see `probe-batch.ts`). */
export function* candidateFeaturesSheetG(engine: Engine, configs: FeatureConfigs, channel: PlayerChannel, team: readonly Readonly<PokemonSet>[], candidates: readonly Pick<Candidate, "choice" | "pending">[], memo: FeatureMemo = createFeatureMemo()): Gen<CandidateFeaturesSheet> {
  const snapshot = configs.snapshot ?? loadRulesSnapshot(engine.commit);
  const hash = featureSetHash(featureSetIdentity(engine, { ...configs, snapshot }, FEATURE_SET_SHEET));
  const formatId = configs.config.format_id;
  const rows = yield* requestRowsG(engine, { ...configs, snapshot }, channel, candidates, memo, {
    hit_steps: true,
    terrain_in_play: true,
    own: (view, state, body) => {
      // A sheet line that the reader could not take leaves no sheet: the assumed sets must not stand in for it unseen.
      const line = `|showteam|${channel.player === "p1" ? "p2" : "p1"}|`;
      if (state.opponent.sheet === undefined && channel.lines.some((one) => one.startsWith(line))) throw new FeatureBuildError("reader_flagged");
      return ownNow(engine, formatId, view, state, body, team);
    },
    foes: (view, state) => {
      const sheet = state.opponent.sheet;
      // The sheet lists the team in the order of the preview, which is the roster's; an Illusion twin the reader added comes after it.
      return sheet === undefined ? assumedFoesG(engine, formatId, view, state, channel) : foesNowG(engine, formatId, view, state, channel, (mon, index, shown) => sheetSetG(engine, configs, view, state, mon, sheet[index], shown));
    },
  });
  memo.state_rows = (memo.state_rows ?? 0) + rows.length;
  return { feature_set: FEATURE_SET_SHEET, feature_set_hash: hash, rows };
}

/** The Pokemon's set from the sheet, or why it has none; whether its ability blocks the shown status is the engine's to say. */
function* sheetSetG(engine: Engine, configs: FeatureConfigs, view: DamageView, state: PublicState, mon: PublicMon, entry: PublicSheetMon | undefined, shown: ShownAbility): Gen<AssumedSet | UnpricedCause> {
  const found = sheetSetOf({ engine, vocabulary: configs.vocabulary, config: configs.config }, mon, entry, configs.assume);
  if (typeof found === "string" || mon.status === null) return found;
  // With another ability in force the set's own blocks nothing; the probe judges the declared one.
  if (abilityToDeclare(givenAbility(engine, configs.config.format_id, mon, found.set.ability), shown.inForce, mon.ability_suppressed) !== undefined) return found;
  return (yield* view.statusBlockedG(found, mon, state)) ? "status_blocked" : found;
}
