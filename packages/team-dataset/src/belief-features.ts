// The composition root of the opponent sheet block (ADR-025 erratum E4 points 1, 4 and 6; ADR-027 section 2). It joins the
// opponent model (`packages/opponent-model`, engine-free: `belief`, `opponentSheet`) with the committed prior and belief
// config, behind the bridge's structural `BeliefFeaturesPort`. The bridge imports none of them. The arm, the prior files and
// their checks are `search-worlds.ts`'s `armParts` (one place reads and checks the committed records: a prior of another
// format, one not derived from the committed generator config, or a role-sets prior over another fill or table is refused).
//
// The block is a pure function of the reader's opponent half, its flags and the trapping check, so it is memoised by the
// canonical evidence projection of the opponent half (what `slotEvidence` reads of each Pokemon, the phantom flag, and
// whether any line was flagged). When the trapping check observes something the block also depends on the foes the constraint reads and
// on what the check answers about them: the key then holds what the constraint reads of every opponent Pokemon, from the function
// the belief itself reads it with (`trapEvidence`), and a kept block is used again only if the check of the new request observes the
// same and gives every answer the block was built from. Memoised and recomputed blocks are equal (a test).

import { type MemoCounts, createBeliefSolver, EVIDENCE_NONE, moveInclusions, opponentSheet, refusedSheet, SHEET_K, sheetFeatureSetHash, sheetRefusalDetail, sheetRefusalOf, slotEvidence, trapEvidence, uninformativeIdentityHash, uninformativeOpponent } from "@areneon/opponent-model";
import { trial } from "@areneon/showdown-bridge";
import type { BeliefFeaturesPort, BeliefThreatsPort, SheetKValues } from "@areneon/showdown-bridge";
import { type SearchWorldsContext, type SearchWorldsFiles, SHEET_BELIEF_CONFIG_FILE, armParts, searchWorldsFiles } from "./search-worlds.ts";

export type BeliefFeaturesContext = Omit<SearchWorldsContext, "arm"> & {
  /** The prior arm. Today's synthetic opponents are the generator's, so `generator-matched` is the primary arm (an upper bound for this evaluation). */
  readonly arm?: SearchWorldsContext["arm"];
  readonly k?: SheetKValues;
  /**
   * `"none"` selects the uninformative mode (#1309): every block and every belief threat is built from the prior alone, from the
   * opponent as the Team Preview gives it, whatever the channel reveals. It has its own identity (so its own source and feature set
   * hashes). Absent: the informative belief, with every byte and hash it had.
   */
  readonly evidence?: typeof EVIDENCE_NONE;
};

/** At most this many memoised evidence projections (oldest first out), and this many blocks of one, for own sides the trapping check answers differently. */
const MEMO_LIMIT = 256;
const KEPT_LIMIT = 4;

type Candidate = Parameters<NonNullable<SheetArgs["trapping"]>["shows"]>[0];

/** A built block with every answer of the trapping check it was built from (none for a check that observes nothing). */
interface Kept {
  readonly asked: [Candidate, string][];
  readonly block: ReturnType<BeliefFeaturesPort["sheet"]>;
}

// The reader's types come through the port (this package does not depend on the reader's package).
type SheetArgs = Parameters<BeliefFeaturesPort["sheet"]>[0];

/** The canonical evidence projection of an opponent half: the key the memo uses. */
export function evidenceKey(opponent: SheetArgs["opponent"], flags: SheetArgs["flags"]): string {
  // The engine-sent sheet (open-sheet formats) is evidence of its own: two games with the same preview and different builds must not share a block.
  const sheet = opponent.sheet?.map((s) => [s.species, s.item, s.ability, [...s.moves].sort(), s.nature, s.gender, s.level]) ?? null;
  return JSON.stringify([flags.length > 0, opponent.roster.map((mon) => [slotEvidence(mon), mon.phantom === true, mon.base_species]), sheet]);
}

/**
 * Where the informative belief refuses for a reader reason: a reader flag or a phantom (Illusion twin) roster entry (`reader_flagged`).
 * The uninformative mode refuses there too and reads no evidence otherwise, so the two arms' refused shares (E4's 1% validity rule) are comparable.
 */
const readerRefuses = (input: { readonly opponent: SheetArgs["opponent"]; readonly flags: SheetArgs["flags"] }): boolean => input.flags.length > 0 || input.opponent.roster.some((mon) => mon.phantom === true);

/** Run `run`; a refusal of the model (a code a consumer falls back on) becomes `otherwise(code)`, a defect of the run throws. */
function refusing<T>(run: () => T, otherwise: (code: NonNullable<ReturnType<typeof sheetRefusalOf>>, detail: string | null) => T): T {
  try {
    return run();
  } catch (error) {
    const code = sheetRefusalOf(error);
    if (code === null) throw error;
    return otherwise(code, sheetRefusalDetail(error));
  }
}

/** Store `value` under `key`, the oldest entry out beyond `MEMO_LIMIT`. */
function remember<V>(memo: Map<string, V>, key: string, value: V): V {
  if (memo.size >= MEMO_LIMIT) memo.delete(memo.keys().next().value as string);
  memo.set(key, value);
  return value;
}

/** The port: belief over the committed prior, then the closed-regime block. */
export function createBeliefFeatures(context: BeliefFeaturesContext, files: SearchWorldsFiles = searchWorldsFiles(context.vocabulary.format_id)): BeliefFeaturesPort & BeliefThreatsPort & { memo(): MemoCounts } {
  const k = context.k ?? SHEET_K;
  const parts = armParts({ ...context, arm: context.arm ?? "generator-matched" }, files, undefined, SHEET_BELIEF_CONFIG_FILE);
  const { prior, view, beliefConfig, prior_hash, belief_config_hash } = parts;
  const solver = createBeliefSolver({ prior, vocabulary: view, config: beliefConfig });
  const uninformative = context.evidence === EVIDENCE_NONE;
  const identity_hash = uninformative ? uninformativeIdentityHash(parts.identity_hash) : parts.identity_hash;
  const features_hash = sheetFeatureSetHash(identity_hash, k);
  const memo = new Map<string, Kept[]>();
  const roster = new Map(view.roster.map((entry) => [entry.id, entry]));
  const inclusionMemo = new Map<string, ReturnType<BeliefThreatsPort["moveInclusions"]>>();
  return {
    // How often a Pokemon's evidence work was asked for and made: a diagnostic, in no record.
    memo: () => solver.memo(),
    identity_hash,
    features_hash,
    prior_hash,
    belief_config_hash,
    prior_format_id: prior.format_id,
    k,
    // The belief's move inclusions for `probe-damage/3` (no trapping check: the threats read the evidence projection only, so the
    // memo key is complete). A refusal of the model keeps its code (`{ refused }`); a defect throws.
    moveInclusions(input) {
      // The uninformative mode reads the preview opponent, no flags and no trapping: the answer is one value per roster. It refuses
      // exactly where the informative belief refuses for a reader reason (a flag or a phantom entry), so the refused shares of the two arms match.
      if (uninformative && readerRefuses(input)) return { refused: "reader_flagged" };
      const opponent = uninformative ? uninformativeOpponent(input.opponent) : input.opponent;
      const flags = uninformative ? [] : input.flags;
      const key = evidenceKey(opponent, flags);
      const hit = inclusionMemo.get(key);
      if (hit !== undefined) return hit;
      const found = refusing(
        () => moveInclusions(solver.values({ opponent, flags }), opponent),
        (refused) => ({ refused }),
      );
      return remember(inclusionMemo, key, found);
    },
    sheet(input) {
      if (uninformative && readerRefuses(input)) return refusedSheet(input.opponent, "reader_flagged", features_hash);
      const opponent = uninformative ? uninformativeOpponent(input.opponent) : input.opponent;
      const flags = uninformative ? [] : input.flags;
      const trapping = uninformative ? null : input.trapping;
      // The belief ignores a trapping check that observes nothing (`observed` empty), so such a call is a pure function of the
      // evidence projection. With observed levels it is a function of those, the projection, the foes the constraint reads (which are
      // in play, as what, with an ability of their own) and the answers the belief asks for about them.
      const check = trapping !== null && trapping !== undefined && trapping.observed.length > 0 ? trapping : null;
      const key = `${evidenceKey(opponent, flags)}|${check === null ? "" : JSON.stringify([check.observed, opponent.roster.map((mon) => trapEvidence(mon, roster, true))])}`;
      const kept = memo.get(key) ?? remember(memo, key, []);
      const hit = kept.find(({ asked }) => asked.every(([candidate, shown]) => check !== null && check.shows(candidate).join() === shown));
      const t = trial(); // THROWAWAY
      t.port_calls = (t.port_calls ?? 0) + 1;
      if (hit !== undefined) t.port_hits = (t.port_hits ?? 0) + 1;
      if (hit !== undefined) return structuredClone(hit.block);
      t.port_miss_with_same_evidence = (t.port_miss_with_same_evidence ?? 0) + (kept.length > 0 ? 1 : 0);
      const solving = performance.now();
      const before = t.scenario_ms ?? 0;
      const asked: Kept["asked"] = [];
      const noted = check === null ? null : {
        observed: check.observed,
        shows(candidate: Candidate): ReturnType<typeof check.shows> {
          const levels = check.shows(candidate);
          asked.push([candidate, levels.join()]);
          return levels;
        },
      };
      const block = refusing(
        () => opponentSheet(solver.values({ opponent, flags, trapping: noted }), opponent, features_hash, k),
        (code, detail) => (detail === null ? refusedSheet(opponent, code, features_hash) : { ...refusedSheet(opponent, code, features_hash), refusal_detail: detail }),
      );
      t.solve_ms = (t.solve_ms ?? 0) + performance.now() - solving - ((t.scenario_ms ?? 0) - before);
      kept.push({ asked, block: structuredClone(block) });
      if (kept.length > KEPT_LIMIT) kept.shift();
      return block;
    },
  };
}
