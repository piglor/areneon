// The shadow check of native battle games (ADR-031 section 3): after a generation's native play and before its train phase, a
// weighted sample of the native games is replayed on the pinned engine from the plan entry with the recorded choices, and every
// step is compared with what the native engine recorded (`compareBattles`' five items). The result is a `shadow` corpus tally the
// ledger takes (`withCorpus`) and a report the backend's standing decides on (`standing.ts`).
//
// Replay and recording are ports: the training loop (N7) supplies Showdown's replay of a plan entry and the native game's recorded
// steps; this module holds the comparison, the tally and the classification. A replay the pinned reference cannot take (the TS
// enumerator's two-reviver limit) is `REFERENCE_LIMIT`: those games are not compared, their entities are revoked, no taint follows.
import { addItem, type BackendAdmission, type CorpusSpec, type CorpusTally, LEVEL_2_RULE, sha256Jcs, type SizeRule } from "@areneon/differential";
import {
  addBattles,
  type BattleBackend,
  type BattleCorpusDifference,
  type BattleStepOutput,
  type BattleTrace,
  type InteractionClasses,
  newBattleCorpus,
} from "@areneon/differential/battle";
import { NATIVE_BATTLE_FORMAT } from "./battle-backend.ts";
import { type Exposure, exposureOf } from "./exposure.ts";
import { type ShadowGame, weightedShadowSample } from "./shadow-sample.ts";

/** What a replay port answers for a game the pinned reference cannot take. */
export const REFERENCE_LIMIT = "reference_limit" as const;

export class ShadowError extends Error {
  override name = "ShadowError";
}

/** A backend that answers from what the native engine recorded: the shadow's comparison is the replay (trace) against it. */
export function recordedBattleBackend(recorded: ReadonlyMap<string, readonly BattleStepOutput[]>, identity: { backend_commit: string }): BattleBackend {
  const at = new Map<string, number>();
  const take = (battle: string): { ok: true; result: BattleStepOutput } | { ok: false; error: Error } => {
    const steps = recorded.get(battle);
    const k = at.get(battle) ?? 0;
    const out = steps?.[k];
    if (out === undefined) return { ok: false, error: new ShadowError("the recording has no such step") };
    at.set(battle, k + 1);
    return { ok: true, result: structuredClone(out) };
  };
  return {
    id: "recorded-native",
    backend_format: NATIVE_BATTLE_FORMAT,
    backend_commit: identity.backend_commit,
    start: (batch) =>
      batch.map((b) => {
        at.set(b.battle_id, 0);
        const out = take(b.battle_id);
        return out.ok ? { ok: true, result: { handle: b.battle_id, output: out.result } } : out;
      }),
    step: (batch) => batch.map((b) => take(b.handle)),
    release: () => undefined,
  };
}

export interface ShadowInput {
  generation: number;
  attempt: number;
  /** Names what the games were drawn from (the generation's plan hash, 64 hex). */
  plan_hash: string;
  /** The generation's native games, in plan order. */
  games: readonly ShadowGame[];
  ledger: BackendAdmission;
  classes: InteractionClasses;
  rule?: SizeRule;
  /** The games to replay, when they were drawn elsewhere (a part of a generation replays its games of the generation's one sample); absent, the sample is drawn here. */
  sample?: readonly string[];
  /** Showdown's replay of one native game from its plan entry with the recorded choices, or `REFERENCE_LIMIT`. */
  replay(id: string): Promise<BattleTrace | typeof REFERENCE_LIMIT>;
  /** The steps the native engine recorded for the game while it was played. */
  recorded(id: string): readonly BattleStepOutput[];
  backend_commit: string;
  batch_size?: number;
  /** The run's routing format (ADR-031 erratum E31-1; default 1): under 2 the sample's weights count unadmitted listed pairs and the report counts the exposure. */
  routing_format?: 1 | 2;
}

export interface ShadowReport {
  generation: number;
  attempt: number;
  /** The sampled game ids, in plan order. */
  sample: string[];
  /** The shadow corpus (kind `shadow`, id `shadow-g<generation>-a<attempt>`): one item per compared step, one per reference-limit game. */
  tally: CorpusTally;
  /** The first difference of each battle that differs from Showdown's replay. */
  differences: BattleCorpusDifference[];
  /** Sampled games the pinned reference could not replay. */
  reference_limit: string[];
  battles: number;
  steps: number;
  /** Under `routing_format` 2 only: the native games that hold unadmitted listed pairs and how many the shadow sampled. */
  exposure?: Exposure;
}

/** The id of an attempt's shadow corpus. */
export const shadowCorpusId = (generation: number, attempt: number): string => `shadow-g${String(generation).padStart(6, "0")}-a${String(attempt).padStart(3, "0")}`;

/** How the ledger names the corpus of an attempt's shadow sample. */
export const shadowCorpus = ({ generation, attempt, plan_hash }: Pick<ShadowInput, "generation" | "attempt" | "plan_hash">, sample: readonly string[]): CorpusSpec => ({
  id: shadowCorpusId(generation, attempt),
  kind: "shadow",
  seed: sha256Jcs({ generation, attempt, games: [...sample] }),
  pool: plan_hash,
  battles: sample.length,
});

/** A sample drawn elsewhere, in the games' order: every id one of the games, named once. */
function givenSample(sample: readonly string[], byId: ReadonlyMap<string, ShadowGame>): string[] {
  const named = new Set(sample);
  if (named.size !== sample.length) throw new ShadowError("the given shadow sample names a game twice");
  if (sample.some((id) => !byId.has(id))) throw new ShadowError("the given shadow sample names a game that is not among the native games");
  return [...byId.keys()].filter((id) => named.has(id));
}

/** Replay and compare the sample of `input.games`; null when there are no native games (nothing to check). */
export async function runShadow(input: ShadowInput): Promise<ShadowReport | null> {
  if (input.games.length === 0) return null;
  if (new Set(input.games.map((g) => g.id)).size !== input.games.length) throw new ShadowError("the generation's native games must have distinct ids");
  const byId = new Map(input.games.map((g) => [g.id, g]));
  const sample = input.sample === undefined ? weightedShadowSample(input.games, input.ledger, input.rule ?? LEVEL_2_RULE, input.routing_format ?? 1) : givenSample(input.sample, byId);
  const traces: BattleTrace[] = [];
  const limited: string[] = [];
  for (const id of sample) {
    const replay = await input.replay(id);
    if (replay === REFERENCE_LIMIT) limited.push(id);
    else if (replay.battle_id !== id) throw new ShadowError("a replay names another battle than the plan entry it replays");
    else traces.push(replay);
  }
  const corpus = newBattleCorpus(shadowCorpus(input, sample), input.classes);
  const recorded = new Map(traces.map((t) => [t.battle_id, input.recorded(t.battle_id)]));
  addBattles(corpus, input.classes, recordedBattleBackend(recorded, input), traces, input.batch_size ?? 16);
  for (const id of limited) {
    const position = corpus.tally.items;
    const entities = [...new Set((byId.get(id) as ShadowGame).entities)].sort();
    addItem(corpus.tally, { position, key: sha256Jcs({ game: id, class: REFERENCE_LIMIT }), entities, exercised: [], difference: { position, reason: "value", field: REFERENCE_LIMIT, entities } });
    corpus.battles += 1;
  }
  const report: ShadowReport = { generation: input.generation, attempt: input.attempt, sample, tally: corpus.tally, differences: corpus.differences, reference_limit: limited, battles: corpus.battles, steps: corpus.steps };
  if (input.routing_format === 2) report.exposure = exposureOf(input.ledger, input.games, sample);
  return report;
}
