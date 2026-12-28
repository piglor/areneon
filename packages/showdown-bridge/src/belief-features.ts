// The opponent sheet block from the opponent belief (ADR-025 erratum E4 points 1, 3 to 6; ADR-027 section 2): the
// closed-regime `OpponentSheet` a learned policy may read beside its observation. The opponent model is a package of
// its own (`packages/opponent-model`, engine-free) that the bridge does not import; this module is the structural
// shape the bridge needs of it (`BeliefFeaturesPort`) and the engine-backed part around it: the trapping evidence of the
// player's own request (ticket #1127) and the counts of refusals per game.
//
// The block is a pure function of the player's own view: the reader's opponent half and flags at the request, and the
// trapping check of the player's own move request. It takes no sampled world, seed, opponent team, `BattleRecord`,
// `OmniscientLog` or hidden verdict (the type of `SheetInput` has no field for them; `test/belief-features.test.ts` holds
// a type test and a source scan).
//
// A refused belief is a block with `source.refusal` (a fixed code) and every field `unknown`, counted per code: no
// silent zero and no rule fallback. A defect of the run (`BELIEF_DEFECTS`) is thrown by the port and propagates.

import { createInterpreter, createSetFacts, type SetFactsReader, type PublicFlag, type PublicInterpreter, type PublicSide, type PublicState } from "@areneon/public-state";
import type { EngineRequest } from "@areneon/schema/types/v1/engine-request.ts";
import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import type { VersionManifest } from "./formats.ts";
import { engineSheetOf, sheetWithBrought } from "./sheet-builders.ts";
import { type SheetCounts, sortedByCode } from "./sheet-counts.ts";
import type { SheetRegime } from "./sheet-regimes.ts";
import { blockHash, type LeaveOut, replayedBlock } from "./trap-effects.ts";
import { type ScenarioMemo, createTrappingCheck, type TrappingCheckPort } from "./trapping-check.ts";
import type { TeamVocabulary } from "./team-vocabulary.ts";

/** The reviewed `k` values the block was cut with (E4 point 1). */
export interface SheetKValues {
  readonly item: number;
  readonly ability: number;
  readonly nature: number;
  readonly moves: number;
}

/**
 * What the sheet builder needs of the opponent model: the block of the reader's opponent half at a request, or a thrown
 * `BeliefError` for a defect of the run. A refusal is not thrown: it comes back as a block whose `source.refusal` is a code.
 */
export interface BeliefFeaturesPort {
  /** `belief_identity_hash` (ADR-025 section 5). */
  readonly identity_hash: string;
  /** The feature set hash: the block's `source.hash` (names the belief identity, the k values, the rounding and the builder format). */
  readonly features_hash: string;
  readonly prior_hash: string;
  readonly belief_config_hash: string;
  /** The usage prior's `format_id`. */
  readonly prior_format_id: string;
  readonly k: SheetKValues;
  sheet(input: { readonly opponent: PublicSide; readonly flags: readonly PublicFlag[]; readonly trapping?: TrappingCheckPort | null }): OpponentSheet & { readonly refusal_detail?: string };
  /** The belief's move inclusions (`BeliefThreatsPort`); the composition root provides it, a stand-in for the sheet alone may not. */
  moveInclusions?: BeliefThreatsPort["moveInclusions"];
}

/** One move an opponent slot may hold and the belief's probability that it does, in ppm (revealed moves are not listed). */
export interface BeliefMoveInclusion {
  readonly id: string;
  readonly inclusion_ppm: number;
}

/** The inclusions per opponent roster position, or the model's fixed refusal code. */
/** The opponent model's closed refusal codes, as the contract states them (`belief_threats_refused`); a test holds the list equal to the schema's enum. */
export const BELIEF_REFUSAL_CODES = [
  "reader_flagged",
  "team_size",
  "species_not_in_prior",
  "forme_not_in_prior",
  "brought_exceeds_picked",
  "disguise_assignments_exceeded",
  "evidence_has_no_support",
  "legality_redraws_exhausted",
  "empty_distribution",
  "disguise_unsettled",
] as const;
export type BeliefRefusalCode = (typeof BELIEF_REFUSAL_CODES)[number];

export type BeliefMoveInclusions = { readonly refused: BeliefRefusalCode } | { readonly slots: readonly (readonly BeliefMoveInclusion[])[] };

/**
 * What `probe-damage/3` needs of the opponent model (ADR-022, ADR-025 section 3): per opponent roster position, the moves the
 * belief thinks the slot may hold beyond the revealed ones, sorted by inclusion descending then id. A refused belief (a code of
 * the model, or an unsettled identity-hiding member) comes back as `{ refused: code }`, which the feature value states
 * (`belief_threats_refused`) instead of an empty list; a defect throws.
 */
export interface BeliefThreatsPort {
  /** `belief_identity_hash` (ADR-025 section 5): part of the feature set's identity. */
  readonly identity_hash: string;
  moveInclusions(input: { readonly opponent: PublicSide; readonly flags: readonly PublicFlag[] }): BeliefMoveInclusions;
}

export interface BeliefFeaturesContext {
  readonly engine: Engine;
  readonly vocabulary: TeamVocabulary;
  readonly port: BeliefFeaturesPort;
  /** The scenario format id the trapping check starts its battles in (`checkScenario`). */
  readonly scenario_id: string;
  /** Lets the trapping check leave out scenarios that can only say "nothing" (`trap-effects.ts`); absent, every one is played. No block differs. */
  readonly leave_out?: LeaveOut | undefined;
}

/** Everything the block is a function of: the player's own request, own team, the reader's state and its flags. */
export interface SheetInput {
  /** The player's own request, as the engine sent it. */
  readonly request: EngineRequest;
  /** The player's own team as brought. */
  readonly team: readonly Readonly<PokemonSet>[];
  /** The shared reader's state at the request. */
  readonly state: PublicState;
  /** The opponent's half as the belief reads it (`setFactsSide`); `state` keeps the reader's. */
  readonly believed: PublicSide;
  readonly flags: readonly PublicFlag[];
}


export class BeliefFeaturesError extends Error {
  override name = "BeliefFeaturesError";
}

export type { SheetCounts } from "./sheet-counts.ts";

export interface SheetBuilder {
  /** The block at a request. */
  build(input: SheetInput): OpponentSheet;
  /** The counts so far (per game: make one builder per game). */
  counts(): SheetCounts;
}

/**
 * A builder for one game. The port's prior must be of the vocabulary's format (a prior of another format is never used silently).
 *
 * `regime` is the game's (ADR-027 section 3): `closed` (the default, every byte as before) gives the belief's block; `open`
 * gives the engine-sent sheet with `brought_ppm` from the same belief, which holds the sheet as hard evidence (ADR-025
 * erratum E1). A closed builder refuses a state that holds an engine sheet and an open one a state that holds none: the regime
 * comes from the game's format, and a spliced or mislabelled channel stops here.
 */
export function createSheetBuilder(context: BeliefFeaturesContext, regime: SheetRegime = "closed"): SheetBuilder {
  const { engine, vocabulary, port, scenario_id, leave_out } = context;
  if (port.prior_format_id !== vocabulary.format_id) throw new BeliefFeaturesError("the usage prior is for another format than the vocabulary's: it is never used silently");
  let requests = 0;
  let refused = 0;
  const byCode = new Map<string, number>();
  // A builder is one game's: the trapping scenarios of the game that are the same scenario are played once.
  const scenarios: ScenarioMemo = new Map();
  return {
    build({ request, team, state, believed, flags }) {
      if (regime === "closed" && state.opponent.sheet !== undefined) throw new BeliefFeaturesError("a closed-format game has no engine-sent sheet");
      // The open regime's block needs the sheet (and an unflagged channel) before the belief is worth computing.
      const sheet = regime === "open" ? engineSheetOf(state.opponent, flags) : undefined;
      const trapping = createTrappingCheck({ engine, vocabulary, scenario_id, scenarios, leave_out }, { request, team, state });
      // A refusal caused by the engine-sent sheet (`refusal_detail`, not part of the closed block) is counted under its own key.
      const { refusal_detail: detail, ...block } = port.sheet({ opponent: believed, flags, trapping });
      requests += 1;
      const code = block.source.refusal;
      if (code !== undefined) {
        refused += 1;
        const key = detail ?? code;
        byCode.set(key, (byCode.get(key) ?? 0) + 1);
      }
      const built = sheet === undefined ? block : sheetWithBrought(sheet, block, port.features_hash);
      if (leave_out !== undefined && trapping !== null && replayedBlock(blockHash(built), leave_out.ppm)) trapping.replay();
      return built;
    },
    counts: () => ({ requests, refused, refusals: sortedByCode(byCode) }),
  };
}


/** What a seat or the training loader needs to build the block of a request (ADR-027 slice 4). */
export interface SheetSetup {
  readonly engine: Engine;
  readonly vocabulary: TeamVocabulary;
  readonly port: BeliefFeaturesPort;
  /** The scenario format id the trapping check starts its battles in. */
  readonly scenario_id: string;
  /** As in `BeliefFeaturesContext`. */
  readonly leave_out?: LeaveOut | undefined;
}

/** What the worker is expected to state at the handshake: the block's source. */
export const sheetStatement = (setup: Pick<SheetSetup, "port">): { feature_set: string; feature_set_hash: string } => ({ feature_set: SHEET_FEATURE_SET, feature_set_hash: setup.port.features_hash });

/** The feature set id of the first sheet (the opponent model names it too; a test holds them equal). */
export const SHEET_FEATURE_SET = "opponent-sheet/1";

/** Builds the port of the composition root for a vocabulary, reader and pin. */
export type BeliefFeaturesFactory = (context: BeliefFeaturesFactoryContext) => BeliefFeaturesPort;

/** What the factory builds a port for; `evidence: "none"` selects the uninformative mode (#1309), which has its own hashes. */
export interface BeliefFeaturesFactoryContext {
  readonly engine: Engine;
  readonly vocabulary: TeamVocabulary;
  readonly reader_sha256: string;
  readonly manifest: VersionManifest;
  readonly evidence?: BeliefEvidenceMode;
}

/** The evidence modes a run config can name by the hash of its source: the informative belief (absent) and the prior alone. */
export type BeliefEvidenceMode = "none";

/** The modes to try, in order, when a run config names a hash: the informative belief first (undefined), then the uninformative one. */
export const BELIEF_EVIDENCE_MODES: readonly (BeliefEvidenceMode | undefined)[] = [undefined, "none"];

/** A channel that does not end in a request cannot be given a block. */
export class SheetInputError extends Error {
  override name = "SheetInputError";
}

/**
 * The block at the request a player's own channel ends in. The one function the play-time seat and the training loader
 * both call, so a block recomputed from an Episode's channel prefix and own team equals the one that was sent: it reads the
 * lines with the shared reader, takes the request it ends in and the reader's opponent half and flags, and builds.
 */
export function sheetForChannel(builder: SheetBuilder, input: { readonly player: string; readonly lines: readonly string[]; readonly team: readonly Readonly<PokemonSet>[] }): OpponentSheet {
  const read = readTo(builder, input.player, input.lines);
  if (read.kind !== "request") throw new SheetInputError("the channel does not end in a request");
  const state = read.reader.snapshot();
  const request = read.reader.requests()[read.reader.requestCount() - 1] as EngineRequest;
  return builder.build({ request, team: input.team, state, believed: read.sets.side(state.opponent), flags: read.flags });
}

/** A channel read so far: the lines taken, the flags they raised and the kind of the last one. */
interface ChannelRead {
  readonly player: string;
  readonly reader: PublicInterpreter;
  readonly sets: SetFactsReader;
  readonly lines: string[];
  readonly flags: PublicFlag[];
  kind: string;
}

/** The channel each builder last read: a game's requests are growing prefixes of one channel, so a request costs its new lines only. */
const reads = new WeakMap<SheetBuilder, ChannelRead>();

/** The shared reader after `lines`: the builder's own reading continued when they extend it line for line, else a fresh one. The state is that of the lines alone either way. */
function readTo(builder: SheetBuilder, player: string, lines: readonly string[]): ChannelRead {
  let read = reads.get(builder);
  if (read === undefined || read.player !== player || read.lines.length > lines.length || read.lines.some((line, i) => line !== lines[i])) {
    read = { player, reader: createInterpreter({ player }), sets: createSetFacts(player), lines: [], flags: [], kind: "" };
    reads.set(builder, read);
  }
  for (let index = read.lines.length; index < lines.length; index++) {
    const line = lines[index] as string;
    const { kind, flagged } = read.reader.feed(line);
    read.sets.feed(line);
    if (flagged !== null) read.flags.push({ index, line, reason: flagged });
    read.lines.push(line);
    read.kind = kind;
  }
  return read;
}

/** The sheet builders' counts of one process's games, summed (a generation's blocks and refusals by code). */
export class SheetTotals {
  #requests = 0;
  #refused = 0;
  readonly #byCode = new Map<string, number>();

  /** Add the counts of one game's builders (usable as `on_sheet_counts`). */
  readonly add = (_game: number, counts: readonly SheetCounts[]): void => {
    for (const c of counts) {
      this.#requests += c.requests;
      this.#refused += c.refused;
      for (const { code, count } of c.refusals) this.#byCode.set(code, (this.#byCode.get(code) ?? 0) + count);
    }
  };

  /** The totals as one canonical-order object: refusals sorted by code. */
  summary(): SheetCounts {
    return { requests: this.#requests, refused: this.#refused, refusals: sortedByCode(this.#byCode) };
  }

  /** Write the totals to stderr (they are not in the run files yet). */
  readonly report = (): void => {
    console.error(`play-generation: opponent sheet blocks of this process's games: ${JSON.stringify(this.summary())}`);
  };
}
