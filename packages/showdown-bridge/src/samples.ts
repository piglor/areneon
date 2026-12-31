// The shared contract sample corpus (ADR-008 §2): valid and invalid instances
// of every contract, plus reader-invalid ones (ADR-009 §4: schema-valid, but a
// reader must refuse them), most built from the golden battle, which every language
// with contracts must classify the same way, plus their JCS digests. Captured
// by scripts/capture-samples.ts into fixtures/contracts/; CI compares a fresh
// capture with the committed files.

import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import { jcs, type Json } from "./canonical-json.ts";
import { legalChoiceSet } from "./choice-judge.ts";
import { parseJointChoice } from "./damage-aware-choice.ts";
import { evaluationSamples } from "./evaluation-samples.ts";
import { type EngineData, engineDataHash, exportEngineData, exportEngineDataV2 } from "./engine-data.ts";
import type { Engine } from "./engine.ts";
import { episodeFromRecord } from "./episode-io.ts";
import type { Episode } from "./episode.ts";
import { LEAGUE_SEED_DERIVATION } from "./league-seed.ts";
import { damageAwareSamples } from "./damage-aware-samples.ts";
import { usagePriorSamples } from "./usage-prior-samples.ts";
import { usageWeightTableSamples } from "./usage-weight-table-samples.ts";
import { datasetRebindSamples } from "./dataset-rebind-samples.ts";
import { encoderRebindSamples } from "./encoder-rebind-samples.ts";
import { featureSetRebindSamples } from "./feature-set-rebind-samples.ts";
import { worldWritersSamples } from "./world-writers-samples.ts";
import { backendAdmissionSamples } from "./backend-admission-samples.ts";
import { backendEventSamples } from "./backend-event-samples.ts";
import { nativeCheckResultSamples } from "./native-check-result-samples.ts";
import { battleStateSpecSamples } from "./battle-state-spec-samples.ts";
import { battleTraceSamples } from "./battle-trace-samples.ts";
import { searchConfigSamples } from "./search-config-samples.ts";
import { previewSolveConfigSamples } from "./preview-solve-config-samples.ts";
import { mechanicsSamples } from "./mechanics-samples.ts";
import { observe, recordedChannel } from "./player-channel.ts";
import { privateSamples, privateSnapshotSamples } from "./private-samples.ts";
import { privateTestSamples } from "./private-test-samples.ts";
import { ladderRecordSamples } from "./ladder-record-samples.ts";
import { runArchiveIndexSamples } from "./run-archive-index-samples.ts";
import { shareFailureSamples } from "./share-failure-samples.ts";
import { shareManifestSamples } from "./share-manifest-samples.ts";
import { shareOrderSamples } from "./share-order-samples.ts";
import { runCampaignFilesSamples } from "./run-campaign-files-samples.ts";
import { runClaimSamples } from "./run-claim-samples.ts";
import { runWatchRecordSamples } from "./run-watch-record-samples.ts";
import { runInputManifestSamples } from "./run-input-manifest-samples.ts";
import { bestResponseSamples } from "./best-response-samples.ts";
import { scriptedH2HSamples } from "./scripted-h2h-samples.ts";
import { throughputSamples } from "./throughput-samples.ts";
import { leagueRunV2Samples } from "./league-run-v2-samples.ts";
import { progressSamples } from "./progress-samples.ts";
import { contractVersions } from "./policy-protocol.ts";
import { battleClass, stampTeam, teamHash } from "./team-class.ts";
import { canonicalTeamHash, logicalSnapshotHash, recordHash, shardLogicalHash } from "./team-records.ts";
import { exportPaste } from "./teams.ts";
import { SAMPLE_FORMAT, sampleGoldenBattle, sampleMoveClasses, sampleSyntheticFixtureHashes, sampleSyntheticTeam, sampleTeamVocabulary } from "./sample-inputs.ts";
import { readTeamVocabulary, teamVocabularyHash } from "./team-vocabulary.ts";
import { evaluationRunManifest, loadTrainingSet } from "./training-loader.ts";
import { runConfigHash, type TrainingRunConfig } from "./training-run-config.ts";
import type { RequestRecord } from "./runner.ts";
import { CANDIDATE_RULE } from "./waiting-switches.ts";

export const SAMPLES_DIR = fileURLToPath(new URL("../../../fixtures/contracts", import.meta.url));
export const SAMPLE_HASHES = "hashes.json";

/** The bytes a sample file holds: two-space JSON and a newline. */
export const sampleBytes = (content: unknown): string => `${JSON.stringify(content, null, 2)}\n`;

const TIMER = { starting: 420, grace: 90, add_per_turn: 0, max_per_turn: 55, max_first_turn: 90, tick: 5 };

/** A copy of `value` with `change` applied: one mutation per invalid sample. */
function mutated<T>(value: T, change: (copy: Record<string, unknown>) => void): unknown {
  const copy = structuredClone(value) as unknown as Record<string, unknown>;
  change(copy);
  return copy;
}

/**
 * Every sample, keyed by its path under `fixtures/contracts/`:
 * `v1/<contract>/{valid,invalid,reader-invalid}/<case>.json`, plus
 * `hashes.json` mapping each sample's path to the SHA-256 of its JCS bytes.
 * A `reader-invalid` sample passes the schema; the contract's reader refuses it.
 */
export async function contractSamples(engine: Engine): Promise<Record<string, unknown>> {
  const record = await sampleGoldenBattle(engine);
  const known = sampleSyntheticFixtureHashes(engine);
  const team = stampTeam(sampleSyntheticTeam() as PrivateTeamSpec["team"], known);
  // The golden battle has all three phases (golden.test.ts pins GOLDEN_PHASES).
  const first = (phase: RequestRecord["phase"]) => record.requests.p1.find((r) => r.phase === phase) as RequestRecord;
  const preview = first("preview");
  const turn = first("move");
  const force = first("forceSwitch");
  const at = (seq: number) => recordedChannel(record, "p1", seq, battleClass(record.team_hashes, known));
  const context = {
    timer_source: "server" as const,
    timer_rules: TIMER,
    turn_seconds_left: 55,
    bank_seconds_left: 400,
    grace_seconds_left: 0,
    remaining_decisions_estimate: 8,
    safety_margin_ms: 3000,
    submit_within_ms: 20000,
    policy_budget_ms: 19000,
  };
  const legal = legalChoiceSet({ request: preview, showdown_commit: engine.commit, judge: null });
  const previewObservation = await observe({ channel: at(preview.request_seq), team, manifest: record.manifest });
  const battleObservation = await observe({
    channel: at(turn.request_seq),
    team,
    manifest: record.manifest,
    decision_context: context,
  });
  const episode = await episodeFromRecord(record, "p1", {
    team,
    opponent_team: team,
    known_synthetic: known,
    engine,
    behaviour_policy_id: "first-legal@golden",
  });
  const league = { kind: "league", run_id: "league-run-1", seed: record.seed, opponent_policy_id: "first-legal@golden" } as const;
  const evaluation = { kind: "evaluation", run_id: "eval-run-1", sealed: true, seed: record.seed } as const;
  const classed = { opponent_team_data_class: "synthetic" } as const;
  const collected = (collection: unknown) =>
    mutated(episode, (e) => ((e.provenance as Record<string, unknown>).collection = collection));
  const ruled = (value: unknown, candidate_rule: string) => mutated(value as Episode, (e) => ((e.provenance as Record<string, unknown>).candidate_rule = candidate_rule));
  // The golden battle with p1's answers to its move requests rewritten to a switch whose slot shows none: it still waits at the
  // next forced switch, so the rule changes that list. A sample of the record's shape, not of a battle the engine would play.
  const waitingEpisode = ruled(
    mutated(episode, (e) => {
      const moves = new Set(record.requests.p1.filter((r) => r.phase === "move").map((r) => r.request_seq));
      for (const d of e.decisions as Episode["decisions"]) if (moves.has(d.identity.request_seq)) d.choice = "switch 3, switch 4";
    }),
    CANDIDATE_RULE,
  );
  const identity = { request_seq: turn.request_seq, request_hash: turn.request_hash };

  const leagueEpisode = await episodeFromRecord(record, "p1", {
    team,
    opponent_team: team,
    known_synthetic: known,
    engine,
    behaviour_policy_id: "first-legal@golden",
    collection: league,
  });
  const sealedEpisode = await episodeFromRecord(record, "p1", {
    team,
    opponent_team: team,
    known_synthetic: known,
    engine,
    behaviour_policy_id: "first-legal@golden",
    collection: evaluation,
  });
  // Hash-only: all of a sealed run that may leave the isolated store (ADR-009 §4).
  const sealedManifest = await evaluationRunManifest({ run_id: "eval-run-1", sealed: true, episodes: [sealedEpisode] });
  const training = await loadTrainingSet({ engine, episodes: [leagueEpisode], evaluation_manifests: [sealedManifest], known_synthetic: known, behaviour_policy_id: "first-legal@golden" });
  const exampleOf = (kind: "preview" | "battle") => training.examples.find((e) => e.observation.kind === kind) as (typeof training.examples)[number];
  // The stored shape before candidates and outcome: still valid (ADR-010 section 5).
  const legacyExample = mutated(exampleOf("battle"), (e) => {
    delete e.candidates;
    delete e.outcome;
  });
  const legacySet = mutated(training.set, (t) => {
    delete t.learner_ready;
    delete t.behaviour_policy_id;
  });
  const candidatesOf = (count: number) => Array.from({ length: count }, (_, i) => ({ choice: `team ${i}`, pending: false }));
  const [hashA, hashB] = ["a", "b"].map((c) => c.repeat(64)) as [string, string];

  // A slim table (full type list, two entries of each other vocabulary): the
  // complete one is fixtures/showdown/<format>/engine-data.json.
  const full = exportEngineData(engine, SAMPLE_FORMAT);
  const species = full.species.filter((x) => x.base_species === x.id).slice(0, 2);
  const moves = full.moves.slice(0, 2);
  const engineData = {
    ...full,
    species,
    moves,
    items: full.items.slice(0, 2),
    abilities: full.abilities.filter((a) => species.some((x) => x.abilities.includes(a.id))),
    move_targets: [...new Set(moves.map((m) => m.target))].sort(),
    move_flags: [...new Set(moves.flatMap((m) => m.flags))].sort(),
  };
  // Version 2 beside it: the same slim table with the condition list (a short one).
  const full2 = exportEngineDataV2(engine, SAMPLE_FORMAT);
  const engineData2 = { ...engineData, schema_version: 2, conditions: full2.conditions.slice(0, 3) };
  const [speciesA, speciesB] = engineData.species as [(typeof species)[number], (typeof species)[number]];

  // The policy worker's contracts (ADR-010 section 2). A query is the
  // training example's observation and candidates plus a sampling rule; its
  // A2 form adds an rqid and a decision context, which the encoder ignores.
  const policyId = `policy:${"c".repeat(64)}`;
  const queryOf = (kind: "preview" | "battle", sampling: unknown) => {
    const example = exampleOf(kind);
    return {
      schema_version: 1,
      query_id: 1,
      identity: example.observation.identity,
      observation: example.observation,
      candidates: (example.candidates as NonNullable<typeof example.candidates>).map(({ choice, pending }) => ({ choice, pending })),
      sampling,
      policy_id: policyId,
    };
  };
  const sampleBy = { kind: "sample", u: 4503599627370496 };
  const battleQuery = queryOf("battle", sampleBy);
  const previewQuery = queryOf("preview", { kind: "argmax" });
  // ADR-022 section 3: candidate features. A shape sample, not a probe output: the rows are the golden turn
  // request's damaging move parts (the engine's own categories, the candidates' own targets) with invented numbers.
  const featureSetRef = { feature_set: "probe-damage/1", feature_set_hash: createHash("sha256").update("probe-damage/1 sample").digest("hex") };
  const featureRows = (() => {
    const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(SAMPLE_FORMAT).mod) as unknown as { moves: { get(id: string): { category: string } } };
    const active = (turn.request as unknown as { active: { moves: { id: string; target?: string }[] }[] }).active;
    const keys = new Map<string, { slot: number; move: number; target: number; mega: boolean }>();
    for (const { choice } of battleQuery.candidates) {
      parseJointChoice(choice).forEach((part, slot) => {
        if (part.kind !== "move") return;
        const move = active[slot]?.moves[part.index - 1];
        if (move === undefined || dex.moves.get(move.id).category === "Status") return;
        const spread = move.target === "allAdjacentFoes" || move.target === "allAdjacent" || move.target === "randomNormal";
        for (const target of spread ? [1, 2] : part.target !== null && part.target > 0 ? [part.target] : []) {
          keys.set(`${slot}/${part.index}/${target}/${part.mega}`, { slot, move: part.index, target, mega: part.mega });
        }
      });
    }
    const sorted = [...keys.values()].sort((a, b) => a.slot - b.slot || a.move - b.move || a.target - b.target || Number(a.mega) - Number(b.mega));
    return sorted.map((key, i) =>
      i === 1
        ? { kind: "unsupported", ...key, reason: "random_effect" }
        : { kind: "computed", ...key, mean_ppm: 150000 + 12500 * i, max_ppm: 180000 + 12500 * i, min_ppm: 120000 + 12500 * i, ohko_rolls: i === 0 ? null : 0 },
    );
  })();
  // ADR-022 erratum E-22.3.2: the four arrays of `probe-damage/2`, a shape sample as well. The positions, Mega flags and keys
  // are the golden turn request's and candidates' own (the reader rules hold for them); the foes' moves and numbers are invented.
  const feature2Ref = { feature_set: "probe-damage/2", feature_set_hash: createHash("sha256").update("probe-damage/2 sample").digest("hex") };
  const arrays2 = (() => {
    const request = turn.request as unknown as { active: { moves: unknown[] }[] };
    // Branch-free on purpose: the golden turn has two living actives, no Mega Evolution and a bench switch-in (the transport test holds the reader rules on it).
    const positions = new Set<number>(request.active.map((_, slot) => slot));
    const parts = new Set<string>();
    for (const { choice } of battleQuery.candidates) {
      parseJointChoice(choice).forEach((part, slot) => {
        const { index, mega, to } = part as { index?: number; mega?: boolean; to?: number };
        parts.add(`${slot}/${index}/${Number(mega)}`);
        positions.add((to as number) - 1);
      });
    }
    positions.delete(Number.NaN);
    [...parts].filter((part) => part.includes("undefined")).forEach((part) => parts.delete(part));
    const own = [...positions].sort((x, y) => x - y).map((position) => [position, 0] as [number, number]);
    const foes = [1, 2];
    const foeMoves = ["protect", "thunderbolt"]; // sorted by id
    const relations = ["own_first", "tie", "foe_first"];
    return {
      threats: own.flatMap(([position, mega], i) =>
        foes.flatMap((foe) =>
          foeMoves.map((move, j) =>
            (i + foe + j) % 5 === 0
              ? { kind: "unsupported", own: position, mega: mega === 1, foe, move, reason: "random_effect" }
              : { kind: "computed", own: position, mega: mega === 1, foe, move, mean_ppm: 90000 + 7000 * (i + j), max_ppm: 110000 + 7000 * (i + j), min_ppm: 70000 + 7000 * (i + j), ohko_rolls: 0 },
          ),
        ),
      ),
      speeds: own.flatMap(([position, mega], i) =>
        foes.map((foe) =>
          i === 1 && foe === 2
            ? { kind: "unsupported", own: position, mega: mega === 1, foe, reason: "unqueueable" }
            : { kind: "computed", own: position, mega: mega === 1, foe, relation: relations[(i + foe) % 3] },
        ),
      ),
      own_priorities: [...parts]
        .map((part) => part.split("/").map(Number) as [number, number, number])
        .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2])
        .map(([slot, move, mega], i) => (i === 1 ? { kind: "unsupported", slot, move, mega: mega === 1, reason: "fractional_priority" } : { kind: "computed", slot, move, mega: mega === 1, priority: i === 0 ? 0 : 1 })),
      foe_priorities: foes.flatMap((foe) => foeMoves.map((move) => ({ kind: "computed", foe, move, priority: move === "protect" ? 4 : 0 }))),
    };
  })();
  // `probe-damage/3` (ADR-022): `/2`'s arrays and `belief_threats`: moves the belief says a foe may hold (never one of the revealed
  // threats above), each with its inclusion in ppm. A shape sample: the moves and numbers are invented.
  const feature3Ref = { feature_set: "probe-damage/3", feature_set_hash: createHash("sha256").update("probe-damage/3 sample").digest("hex") };
  const beliefMoves: [string, number][] = [["icebeam", 600000], ["surf", 300000]]; // sorted by id
  const beliefThreats = (() => {
    const owns = [...new Map((arrays2.threats as { own: number; mega: boolean }[]).map((t) => [`${t.own}/${t.mega}`, t])).values()];
    return owns.flatMap((t, i) =>
      [1, 2].flatMap((foe) =>
        beliefMoves.map(([move, inclusion_ppm], j) =>
          (i + foe + j) % 4 === 0
            ? { kind: "unsupported", own: t.own, mega: t.mega, foe, move, inclusion_ppm, reason: "random_effect" }
            : { kind: "computed", own: t.own, mega: t.mega, foe, move, inclusion_ppm, mean_ppm: 60000 + 5000 * (i + j), max_ppm: 75000 + 5000 * (i + j), min_ppm: 50000 + 5000 * (i + j), ohko_rolls: 0 },
        ),
      ),
    );
  })();
  const with3 = (query: Record<string, unknown>, parts: Record<string, unknown> = {}): unknown => ({ ...query, candidate_features: { ...feature3Ref, rows: featureRows, ...arrays2, belief_threats: beliefThreats, ...parts } });
  const example3 = (parts: Record<string, unknown> = {}): unknown => ({ ...exampleOf("battle"), candidate_features: { ...feature3Ref, rows: featureRows, ...arrays2, belief_threats: beliefThreats, ...parts } });
  type Keyed = { own: number; mega: boolean; foe: number; move: string };
  const sortedBelief = (rows: Record<string, unknown>[]): unknown[] =>
    [...rows].sort((x, y) => {
      const a = x as unknown as Keyed;
      const b = y as unknown as Keyed;
      return a.own - b.own || Number(a.mega) - Number(b.mega) || a.foe - b.foe || (a.move < b.move ? -1 : a.move > b.move ? 1 : 0);
    });
  const beliefRow = (change: Record<string, unknown>): Record<string, unknown> => ({ ...(beliefThreats[0] as Record<string, unknown>), ...change });
  const with2 = (query: Record<string, unknown>, parts: Record<string, unknown> = {}, rows: unknown = featureRows): unknown => ({ ...query, candidate_features: { ...feature2Ref, rows, ...arrays2, ...parts } });
  const dropArray = (value: unknown, name: keyof typeof arrays2): unknown => mutated(value as Record<string, unknown>, (v) => (v.candidate_features = Object.fromEntries(Object.entries(v.candidate_features as Record<string, unknown>).filter(([key]) => key !== name))));
  const example2 = (parts: Record<string, unknown> = {}): unknown => ({ ...exampleOf("battle"), candidate_features: { ...feature2Ref, rows: featureRows, ...arrays2, ...parts } });
  const reversed = (list: unknown[]): unknown[] => [...list].reverse();
  // ADR-022 erratum E-22.5.3: `probe-outcome/1` holds the four arrays of `/2` and `outcomes`, one block of rows per own move part of the
  // candidates (the golden turn's own parts and targets) and opposing-action branch: `switch`, then the targeted foe's revealed moves in id
  // order, or one assumed branch. A shape sample: the moves and numbers are invented.
  const featureOutcomeRef = { feature_set: "probe-outcome/1", feature_set_hash: createHash("sha256").update("probe-outcome/1 sample").digest("hex") };
  const outcomeRows = (() => {
    const parts = new Map<string, { slot: number; move: number; target: number; mega: boolean }>();
    for (const { choice } of battleQuery.candidates) {
      parseJointChoice(choice).forEach((part, slot) => {
        if (part.kind !== "move") return;
        const target = part.target ?? 0;
        parts.set(`${slot}/${part.index}/${target}/${part.mega}`, { slot, move: part.index, target, mega: part.mega });
      });
    }
    const sorted = [...parts.values()].sort((a, b) => a.slot - b.slot || a.move - b.move || a.target - b.target || Number(a.mega) - Number(b.mega));
    return sorted.flatMap((key, i) => {
      const switchRow = { kind: "computed", ...key, action: "switch", foe_move: null, assumed: false, precondition: "passes", precondition_ppm: 1000000, hit_ppm: 950000, success_ppm: 950000 };
      if (i % 3 === 2) return [switchRow, { kind: "computed", ...key, action: "move", foe_move: "protect", assumed: true, precondition: "passes", precondition_ppm: 1000000, hit_ppm: 1000000, success_ppm: 1000000 }];
      const protect = i % 4 === 1 ? { precondition: "fails", precondition_ppm: 0, hit_ppm: 0, success_ppm: 0 } : { precondition: "chance", precondition_ppm: 500000, hit_ppm: 1000000, success_ppm: 500000 };
      const thunderbolt = i % 5 === 3 ? { kind: "unsupported", reason: "history_unknown" } : { kind: "computed", precondition: "passes", precondition_ppm: 1000000, hit_ppm: 800000, success_ppm: 800000 };
      const branch = (foe_move: string, values: Record<string, unknown>) => ({ kind: "computed", ...key, action: "move", foe_move, assumed: false, ...values });
      return [switchRow, branch("protect", protect), branch("thunderbolt", thunderbolt)];
    });
  })();
  const withOutcome = (query: Record<string, unknown>, parts: Record<string, unknown> = {}): unknown => ({ ...query, candidate_features: { ...featureOutcomeRef, rows: featureRows, ...arrays2, outcomes: outcomeRows, ...parts } });
  const exampleOutcome = (parts: Record<string, unknown> = {}): unknown => ({ ...exampleOf("battle"), candidate_features: { ...featureOutcomeRef, rows: featureRows, ...arrays2, outcomes: outcomeRows, ...parts } });
  const outcomeRow = (index: number, change: Record<string, unknown>): Record<string, unknown> => ({ ...(outcomeRows[index] as Record<string, unknown>), ...change });
  const unsupportedOutcome = (index: number, reason: string): Record<string, unknown> => {
    const { slot, move, target, mega, action, foe_move, assumed } = outcomeRows[index] as Record<string, unknown>;
    return { kind: "unsupported", slot, move, target, mega, action, foe_move, assumed, reason };
  };
  const swapped = (rows: unknown[]): unknown[] => [rows[1], rows[0], ...rows.slice(2)];
  const firstPart = (rows: Record<string, unknown>[]): Record<string, unknown>[] => rows.filter((r) => r.slot === rows[0]?.slot && r.move === rows[0]?.move && r.target === rows[0]?.target && r.mega === rows[0]?.mega);
  const withFeatures = (query: Record<string, unknown>, rows: unknown): unknown => ({ ...query, candidate_features: { ...featureSetRef, rows } });
  const featuresOnExample = (rows: unknown): unknown => ({ ...exampleOf("battle"), candidate_features: { ...featureSetRef, rows } });
  const rowAt = (index: number): Record<string, unknown> => featureRows[index] as Record<string, unknown>;

  // ADR-027 section 2, ADR-025 erratum E4: the opponent sheet block. Shape samples with invented numbers: the species are
  // generic ids, the ppm values follow the rounding and ordering rules the readers hold (sorted by ppm then id, other_ppm the rest).
  const sheetHash = createHash("sha256").update("opponent-sheet sample").digest("hex");
  const SHEET_SPECIES = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
  const sheetSlot = (species: string, change: Record<string, unknown> = {}): Record<string, unknown> => ({
    species,
    brought_ppm: 666667,
    brought_source: "predicted",
    item: { source: "predicted", entries: [{ id: "ix", ppm: 600000 }, { id: null, ppm: 300000 }], other_ppm: 100000 },
    ability: { source: "revealed", entries: [{ id: "a1", ppm: 1000000 }], other_ppm: 0 },
    nature: { source: "predicted", entries: [{ id: "adamant", ppm: 250000 }, { id: "jolly", ppm: 250000 }], other_ppm: 500000 },
    moves: { source: "predicted", entries: [{ id: "protect", inclusion_ppm: 1000000 }, { id: "surf", inclusion_ppm: 700000 }, { id: "icebeam", inclusion_ppm: 300000 }], slots_known: 1 },
    ...change,
  });
  const sheetOf = (kind: string, slot: (species: string) => Record<string, unknown>, source: Record<string, unknown> = {}): Record<string, unknown> => ({
    source: { kind, hash: sheetHash, ...source },
    slots: SHEET_SPECIES.map(slot),
  });
  const unknownSlot = (species: string): Record<string, unknown> => ({
    species,
    brought_ppm: 0,
    brought_source: "unknown",
    item: { source: "unknown", entries: [], other_ppm: 0 },
    ability: { source: "unknown", entries: [], other_ppm: 0 },
    nature: { source: "unknown", entries: [], other_ppm: 0 },
    moves: { source: "unknown", entries: [], slots_known: 0 },
  });
  const exactSlot = (species: string): Record<string, unknown> =>
    sheetSlot(species, {
      item: { source: "sheet", entries: [{ id: "ix", ppm: 1000000 }], other_ppm: 0 },
      ability: { source: "sheet", entries: [{ id: "a1", ppm: 1000000 }], other_ppm: 0 },
      nature: { source: "sheet", entries: [{ id: "jolly", ppm: 1000000 }], other_ppm: 0 },
      moves: { source: "sheet", entries: ["icebeam", "protect", "surf", "thunderbolt"].map((id) => ({ id, inclusion_ppm: 1000000 })), slots_known: 4 },
    });
  const revealedOnlySlot = (species: string): Record<string, unknown> =>
    sheetSlot(species, {
      brought_ppm: 0,
      brought_source: "unknown",
      item: { source: "revealed", entries: [{ id: "ix", ppm: 1000000 }], other_ppm: 0 },
      ability: { source: "unknown", entries: [], other_ppm: 0 },
      nature: { source: "unknown", entries: [], other_ppm: 0 },
      moves: { source: "revealed", entries: ["icebeam", "protect", "surf", "thunderbolt"].map((id) => ({ id, inclusion_ppm: 1000000 })), slots_known: 4 },
    });
  const beliefSheet = sheetOf("belief", sheetSlot);
  const sheetSetRef = { feature_set: "opponent-sheet/1", feature_set_hash: sheetHash };
  const sheetWith = (change: (slot: Record<string, unknown>) => void, base: Record<string, unknown> = beliefSheet): unknown => mutated(base, (b) => change((b.slots as Record<string, unknown>[])[0] as Record<string, unknown>));
  const field = (slot: Record<string, unknown>, name: string): Record<string, unknown> => slot[name] as Record<string, unknown>;
  const withRqid = (line: string): string =>
    line.startsWith("|request|") ? `|request|${JSON.stringify({ ...JSON.parse(line.slice("|request|".length)), rqid: 7 })}` : line;
  const battleQueryA2 = mutated(battleQuery, (q) => {
    q.query_id = 2;
    const observation = q.observation as { identity: Record<string, unknown>; log: string[]; decision_context?: unknown };
    observation.identity = { ...observation.identity, rqid: 7 };
    observation.log = observation.log.map(withRqid);
    observation.decision_context = context;
    q.identity = observation.identity;
    q.sampling = { kind: "argmax" };
  });
  const recommendation = {
    schema_version: 1,
    identity: battleQuery.identity,
    choice: battleQuery.candidates[0]?.choice,
    source_policy_id: policyId,
    elapsed_ms: 3,
    deadline_outcome: "in_budget",
  };
  const replyOf = (reply: unknown) => ({ schema_version: 1, query_id: 1, reply });
  // ADR-026 section 5: an evaluate query is answered by an EvaluationReply, one prior entry per candidate (invented numbers).
  const evalQuery = queryOf("battle", { kind: "evaluate" });
  // ADR-026 erratum E2 decision 7: a value query has no candidate and no rows; its reply is a value.
  const valueQuery = { ...queryOf("battle", { kind: "value" }), candidates: [] };
  const valueOf = (value_ppm: number) => ({
    schema_version: 1,
    query_id: 1,
    reply: { kind: "value", value: { identity: battleQuery.identity, value_ppm } },
  });
  const evaluationOf = (prior_ppm: number[], value_ppm: number) => ({
    schema_version: 1,
    query_id: 1,
    reply: { kind: "evaluation", evaluation: { identity: battleQuery.identity, prior_ppm, value_ppm } },
  });
  const withChoice = (reply: ReturnType<typeof evaluationOf>, choice: unknown) => ({ ...reply, reply: { ...reply.reply, evaluation: { ...reply.reply.evaluation, choice } } });
  const priorOf = (count: number): number[] => {
    const prior = Array.from({ length: count }, (_, i) => Math.floor(1000000 / (2 ** (i + 1))));
    prior[count - 1] = 1000000 - prior.slice(0, count - 1).reduce((a, b) => a + b, 0);
    return prior;
  };
  const hello = { schema_version: 1, message: { kind: "hello", contracts: contractVersions() } };
  const checkpoints = [
    { role: "battle", checkpoint_id: hashA },
    { role: "preview", checkpoint_id: hashB },
  ];
  const ready = {
    schema_version: 1,
    message: {
      kind: "ready",
      contracts: contractVersions(),
      encoder_version: "stub-1",
      engine_data_hash: engineDataHash(full),
      checkpoints,
    },
  };
  const readyWith = (change: (m: Record<string, unknown>) => void) => mutated(ready, (r) => change(r.message as Record<string, unknown>));
  const helloWith = (change: (m: Record<string, unknown>) => void) => mutated(hello, (h) => change(h.message as Record<string, unknown>));
  const contractsOf = () => contractVersions() as unknown as Record<string, unknown>[];

  // A CheckpointRecord (ADR-010 section 5): ids are placeholders, the shape is what the corpus pins.
  const hexOf = (c: string): string => c.repeat(64);
  // ADR-026 erratum E2 decision 4: the search label. Shape samples with invented numbers over the golden battle example's candidates.
  const priorPpm = (n: number): number[] => Array.from({ length: n }, (_, i) => (i === 0 ? 1000000 - (n - 1) * 1000 : 1000));
  const battleCandidates = (exampleOf("battle").candidates ?? []).length;
  const targetOf = (change: (t: { prior_ppm: number[]; entries: { candidate: number; q_ppm: number }[] }) => void): Record<string, unknown> => {
    const target = { prior_ppm: priorPpm(battleCandidates), entries: [{ candidate: 0, q_ppm: 620000 }, { candidate: 3, q_ppm: 480000 }, { candidate: 5, q_ppm: 510000 }] };
    change(target);
    return { ...exampleOf("battle"), search_target: target };
  };
  const labelsSet = (change: (l: Record<string, unknown>) => void = () => {}): Record<string, unknown> => {
    const labels: Record<string, unknown> = { search_identity_hash: hexOf("c"), labelled: training.set.examples, refused: [{ reason: "belief_refused", count: 1 }, { reason: "below_min_valid", count: 2 }] };
    change(labels);
    return { ...training.set, search_labels: labels };
  };
  const checkpointRecord = {
    schema_version: 1,
    checkpoint_id: hexOf("1"),
    role: "battle",
    lineage_id: "main-0",
    parent: hexOf("2"),
    league_opponents: [hexOf("3"), hexOf("4")],
    training_set_hashes: [hexOf("5"), hexOf("6")],
    team_set_manifest_hash: hexOf("7"),
    run_config_hash: hexOf("8"),
    learner_state_hash: hexOf("9"),
    encoder_version: `enc1:${hexOf("e")}`,
    data_class: "synthetic",
    manifest: record.manifest,
  };
  const recordWith = (change: (r: Record<string, unknown>) => void) => mutated(checkpointRecord, change);
  // Simulators (ADR-031 section 4), sorted by their JCS bytes: backend_commit and admission_hash decide the order here.
  const nativeSimulators = [
    { kind: "battle-native", backend_format: 1, backend_commit: "1".repeat(40), admission_hash: hexOf("a") },
    { kind: "battle-native", backend_format: 1, backend_commit: "2".repeat(40), admission_hash: hexOf("b") },
  ];
  const routedSimulators = [
    { kind: "battle-native", backend_format: 1, backend_commit: "1".repeat(40), admission_hash: hexOf("a"), routing_format: 2, tier: "full" },
    { kind: "battle-native", backend_format: 1, backend_commit: "2".repeat(40), admission_hash: hexOf("b"), routing_format: 2, tier: "provisional" },
  ];
  // The passed check with the run's own model (ADR-031 erratum E31.2), and one that was made for something else.
  const ownModelCheck = {
    result_hash: hexOf("c"),
    backend_commit: "1".repeat(40),
    showdown_commit: (checkpointRecord as { manifest: { showdown_commit: string } }).manifest.showdown_commit,
    admission_hash: hexOf("a"),
    generation: 30,
    preview: hexOf("d"),
    battle: hexOf("e"),
    battles: 24_000,
    steps: 250_000,
  };
  const checkedWith = (change: Record<string, unknown>) => recordWith((r) => (r.simulators = [{ ...routedSimulators[0], own_model_check: { ...ownModelCheck, ...change } }]));

  // The team system's records (ADR-013 section 4). The team is the golden
  // synthetic one; ids and keys that name no real artefact are placeholders.
  const goldenSets = sampleSyntheticTeam();
  const labelSet = {
    schema_version: 1,
    label_set_id: "golden-labels",
    labels: [
      {
        label_id: "speed_control",
        values: [
          { value: "trick_room", when: { kind: "has_move", moves: ["trickroom"] } },
          { value: "tailwind", when: { kind: "has_move", moves: ["tailwind"] } },
        ],
        default: "neither",
      },
      { label_id: "fake_out", values: [{ value: "yes", when: { kind: "has_move", moves: ["fakeout"] } }], default: "no" },
      {
        label_id: "sun_setter",
        values: [{ value: "yes", when: { kind: "all_of", of: [{ kind: "has_ability", abilities: ["drought"] }, { kind: "has_move", moves: ["sunnyday"] }] } }],
        default: "no",
      },
    ],
  };
  const labelSetHash = recordHash(labelSet);
  const teamRecord = {
    schema_version: 1,
    data_class: "synthetic",
    team_hash: teamHash(goldenSets),
    canonical_team_hash: canonicalTeamHash(goldenSets),
    paste: exportPaste(engine, goldenSets),
    origin: { dataset_id: "golden-1", split: "dev", index: 0, draw_counter: 0 },
    label_set_hash: labelSetHash,
    labels: [
      { label_id: "speed_control", value: "neither" },
      { label_id: "fake_out", value: "yes" },
      { label_id: "sun_setter", value: "no" },
    ],
  };
  const recordWithTeam = (change: (r: Record<string, unknown>) => void) => mutated(teamRecord, change);
  const generatorConfig = {
    schema_version: 1,
    config_id: "golden-config",
    iv: 31,
    stat_point_max_per_stat: 32,
    gender_policy: "unset",
    nickname_policy: "none",
    default_item_weight: 1,
    item_weights: [
      { item: full.items[0]?.id as string, weight: 3 },
      { item: full.items[1]?.id as string, weight: 5 },
    ],
    d_max: 4_000_000,
    pilot_draws: 40_000,
    pilot_min_hits: 20,
    n_stratum_min: 2,
    fill_quantile_permille: 990,
    sealed_margin_permille: 200,
    range_draws_log2: 20,
    range_margin_permille: 100,
    shard_rows_log2: 18,
    two_platform_bound: 1_000_000,
    sampled_ranges: 16,
  };
  const configWith = (change: (c: Record<string, unknown>) => void) => mutated(generatorConfig, change);
  const mixtureRoleSets = { kind: "role_sets", role_set_table_hash: hexOf("b"), share_permille: 700 };
  const mixtureUniform = { kind: "uniform", share_permille: 300 };
  const mixtureUsage = { kind: "usage", share_permille: 500, usage_table_hash: hexOf("c"), species_root: 2, set_root: 1, floor_permille: 100 };
  const mixture = (components: unknown[] = [mixtureRoleSets, mixtureUniform]) => ({ kind: "mixture", components });
  const gates = (change: Record<string, unknown> = {}) => ({ p2_min_accept_permille: 500, p3_min_bits: 40, p4_min_strata_permille: 750, ...change });
  // The frozen sample vocabulary is read, not exported: the export takes seconds, and sample-engine.test.ts holds its hash equal to a fresh export at the sample commit.
  const fullVocabulary = readTeamVocabulary(sampleTeamVocabulary(), full);
  const vocabularyEntries = fullVocabulary.roster.filter((r) =>
    full.species.some((x) => x.id === r.id && x.base_species === r.id),
  ).slice(0, 2).map((r) => ({ ...r, moves: r.moves.slice(0, 2) as [string, ...string[]] }));
  // A slim table of just what the slim vocabulary names, so its reader can close every id (the complete one is fixtures/showdown/<format>/team-vocabulary.json).
  const vocabularyTable: EngineData = {
    ...full,
    species: full.species.filter((x) => vocabularyEntries.some((r) => r.id === x.id)),
    moves: full.moves.filter((m) => vocabularyEntries.some((r) => r.moves.includes(m.id))),
    items: full.items.slice(0, 2),
    abilities: full.abilities.filter((a) => full.species.some((x) => vocabularyEntries.some((r) => r.id === x.id) && x.abilities.includes(a.id))),
  };
  const vocabulary = {
    ...fullVocabulary,
    engine_data_hash: engineDataHash(vocabularyTable),
    natures: fullVocabulary.natures.slice(0, 3),
    items: vocabularyTable.items.map((i) => i.id),
    roster: vocabularyEntries.map((r) => ({ ...r, abilities: [...(vocabularyTable.species.find((x) => x.id === r.id)?.abilities as [string, ...string[]])].sort() as [string, ...string[]] })),
  };
  const vocabularyWith = (change: (v: Record<string, unknown>) => void) => mutated(vocabulary, change);
  // Role sets (ADR-020 section 3) over the same slim vocabulary: each species gets two sets from its pool, so every reader rule has a sample.
  const roleSets = {
    schema_version: 1,
    showdown_commit: vocabulary.showdown_commit,
    format_id: vocabulary.format_id,
    engine_data_hash: vocabulary.engine_data_hash,
    vocabulary_hash: teamVocabularyHash(vocabulary as never),
    source_path: "data/random-battles/champions/doubles-sets.json",
    source_sha256: hexOf("5"),
    species: vocabulary.roster.map((r) => ({
      id: r.id,
      sets: [
        { role: "Doubles Bulky Attacker", moves: [...r.moves], abilities: [r.abilities[0]] },
        { role: "Doubles Support", moves: [r.moves[0]], abilities: [...r.abilities] },
      ],
    })),
  };
  const roleSetsWith = (change: (t: Record<string, unknown>) => void) => mutated(roleSets, change);
  // The move classes (#1164): the frozen file, read; the complete table closes against `full`.
  const moveClasses = sampleMoveClasses();
  const moveClassesWith = (change: (t: Record<string, unknown>) => void) => mutated(moveClasses, change);
  const firstSets = (t: Record<string, unknown>) => (t.species as { sets: Record<string, unknown>[] }[])[0]?.sets as Record<string, unknown>[];
  const datasetManifest = {
    schema_version: 1,
    data_class: "synthetic",
    dataset_id: "golden-1",
    plan_id: "golden-plan-1",
    generator: {
      generator_commit: "a".repeat(40),
      config_hash: recordHash(generatorConfig),
      label_set_hash: labelSetHash,
      vocabulary_hash: teamVocabularyHash(vocabulary as never),
      manifest: record.manifest,
    },
    key: { kind: "public", generation_key: hexOf("1"), assignment_key: hexOf("2") },
    d_max: 4_000_000,
    pilot_draws: 40_000,
    splits: [
      { split: "dev", teams: 5, cells: [{ stratum: 0, pilot_hits: 21_000, quota: 3 }, { stratum: 7, pilot_hits: 40, quota: 2 }] },
      { split: "validation", teams: 2, cells: [{ stratum: 0, pilot_hits: 21_000, quota: 2 }] },
    ],
    reference_pool_hash: hexOf("3"),
    rejection_log: { log_sha256: hexOf("4"), draws: 52_000, rejections: 300, duplicates: 2, overflows: 51_000 },
  };
  const datasetWith = (change: (d: Record<string, unknown>) => void) => mutated(datasetManifest, change);
  const shardOf = (split: string, rows: number, seed: string, ranges: { stratum: number; first_row: number; rows: number }[]) => ({
    object_key: `pub/v1/shards/${hexOf(seed)}`,
    file_sha256: hexOf(seed),
    bytes: 4096 * rows,
    logical_hash: shardLogicalHash([hexOf(seed), hexOf("0")]),
    rows,
    split,
    cell_ranges: ranges,
  });
  const sealSnapshot = (snapshot: Record<string, unknown>): Record<string, unknown> => ({
    ...snapshot,
    logical_snapshot_hash: logicalSnapshotHash(snapshot as never),
  });
  const snapshotBase = {
    schema_version: 1,
    data_class: "synthetic",
    snapshot_id: "golden-snapshot-1",
    dataset_hashes: [recordHash(datasetManifest)],
    manifest: record.manifest,
    vocabulary_hash: teamVocabularyHash(vocabulary as never),
    logical_snapshot_hash: hexOf("0"),
    shard_key: hexOf("5"),
    shards: [shardOf("dev", 5, "6", [{ stratum: 0, first_row: 0, rows: 3 }, { stratum: 7, first_row: 3, rows: 2 }])],
    cells: [{ split: "dev", stratum: 0, rows: 3 }, { split: "dev", stratum: 7, rows: 2 }],
    writer: { name: "duckdb", version: "1.5.6", binary_sha256: hexOf("7") },
    parquet_schema_version: 1,
  };
  const snapshot = sealSnapshot(snapshotBase);
  const snapshotWith = (change: (s: Record<string, unknown>) => void) => mutated(snapshot, change);
  // The same data after a second dataset: a parent, and a validation shard.
  const extendedSnapshot = sealSnapshot({
    ...snapshotBase,
    parent_snapshot_hash: hexOf("8"),
    shards: [
      ...snapshotBase.shards,
      shardOf("validation", 2, "9", [{ stratum: 0, first_row: 0, rows: 2 }]),
    ],
    cells: [...snapshotBase.cells, { split: "validation", stratum: 0, rows: 2 }],
  });
  // A TrainingRunConfig (ADR-010 section 5): the tiny run the CPU end-to-end tests train, in the corpus so every language reads the same record.
  const runConfig = {
    schema_version: 1,
    lineage_id: "tiny-main",
    format_id: SAMPLE_FORMAT,
    seeds: { run_key: "tiny-run", init_preview: 11, init_battle: 12, learner: 13 },
    model: {
      encoder: { volatile_buckets: 4, condition_buckets: 4, max_moves: 4, max_team: 6, max_picks: 4, stat_scale: 500, turn_scale: 100 },
      d_model: 16,
      n_layers: 1,
      n_heads: 2,
      d_ff: 32,
    },
    generation: {
      games: 4,
      baseline_games: [{ actor: "random-legal", policy_id: "random-legal@tiny", games: 2 }],
      excluded_abilities: ["Illusion"],
      max_turns: 6,
      n_parallel: 2,
      latency_budget_ms: { preview_ms: 30000, battle_ms: 30000 },
      handshake_timeout_ms: 60000,
      max_line_bytes: 4000000,
    },
    ppo: {
      epochs: 2,
      minibatch_size: 16,
      learning_rate_micro: 1000,
      discount_micro: 1000000,
      gae_lambda_micro: 950000,
      clip_micro: 200000,
      value_coef_micro: 500000,
      entropy_coef_micro: 10000,
      max_grad_norm_micro: 500000,
      adam_beta1_micro: 900000,
      adam_beta2_micro: 999000,
      adam_eps_nano: 10,
      normalize_advantages: true,
    },
    learner: { device: "cpu", threads: 1 },
  };
  // A CloneRunConfig (ADR-019 track 1): the tiny supervised cloning run, in the corpus so every language reads the same record.
  const cloneConfig = {
    schema_version: 1,
    lineage_id: "tiny-clone",
    format_id: SAMPLE_FORMAT,
    seeds: { run_key: "tiny-clone-run", init_preview: 21, init_battle: 22, learner: 23 },
    model: runConfig.model,
    teacher: { behaviour_policy_id: "damage-aware@tiny", training_set_hash: "c".repeat(64) },
    clone: {
      epochs: 3,
      minibatch_size: 16,
      learning_rate_micro: 3000,
      adam_beta1_micro: 900000,
      adam_beta2_micro: 999000,
      adam_eps_nano: 10,
      max_grad_norm_micro: 1000000,
      holdout: { key: "d".repeat(64), ppm: 200000 },
    },
    learner: { device: "cpu", threads: 1 },
  };
  // A LeagueRunRecord (ADR-009 section 3): one generation of the tiny run, tied to that config by its hash.
  const pairId = `policy:${"a".repeat(64)}`;
  const leagueRun = {
    schema_version: 1,
    run_id: "tiny-run",
    run_config_hash: await runConfigHash(runConfig as unknown as TrainingRunConfig),
    generation: 1,
    seed_derivation: LEAGUE_SEED_DERIVATION,
    plan_hash: "b".repeat(64),
    pair_policy_id: pairId,
    games: 6,
    played: 5,
    forfeits: 1,
    forfeit_causes: [{ cause: "crash", count: 1 }],
    episodes: 10,
    opponents: [
      { opponent_policy_id: pairId, games: 4 },
      { opponent_policy_id: "random-legal@tiny", games: 2 },
    ],
  };
  // A generation that also played the damage-aware baseline (ADR-018 sections 5, 7): its identity hash and the summed counts.
  const damageId = "damage-aware@v1";
  const baselineCounts = { decisions: 40, preview_decisions: 3, scored_decisions: 31, queries: 410, probe_runs: 300, unsupported_queries: 36, reader_fallbacks: 1, assumed_set_fallbacks: 0, epsilon_plays: 0 };
  const damageEntry = { policy_id: damageId, identity_hash: "c".repeat(64), games: 3, counts: baselineCounts };
  const damageOpponents = [
    { opponent_policy_id: damageId, games: 3 },
    { opponent_policy_id: pairId, games: 4 },
    { opponent_policy_id: "random-legal@tiny", games: 2 },
  ];
  const damageRun = { ...leagueRun, games: 9, played: 8, episodes: 16, opponents: damageOpponents, baselines: [damageEntry] };
  const damageRunWith = (change: (r: Record<string, unknown>) => void) => mutated(damageRun, change);
  const damageEntryWith = (change: (e: Record<string, unknown>) => void) => damageRunWith((r) => (r.baselines = [mutated(damageEntry, change)]));
  // A RunMetrics record (ADR-010 erratum A1, item 3): one generation of the tiny run on a CPU learner.
  const runMetrics = {
    schema_version: 1,
    run_config_hash: await runConfigHash(runConfig as unknown as TrainingRunConfig),
    generation: 1,
    phase_ms: { play: 41_250, write: 310, load: 1_900, train: 8_400, seal: 120 },
    counts: { games: 6, decisions: 480, optimiser_steps: 36 },
    per_hour: { games: 523, decisions: 205_714, optimiser_steps: 15_428 },
    peak_accelerator_memory_bytes: null,
    device: "cpu",
    threads: 1,
  };
  // A profiled generation (ADR-028 section 1): invented figures of two game processes, one policy worker and the load split.
  const profileSample = (): Record<string, unknown> => ({
    decisions: 480,
    game_processes: {
      processes: 2,
      cpu_ms: 61_000,
      e_sim_ms: 9_000,
      e_judge_ms: 6_500,
      e_probe_ms: 11_000,
      o_obs_ms: 4_000,
      ipc_wait_ms: 38_000,
      pool_load_ms: 2_100,
      merge_ms: 900,
      per_process: [
        { cpu_ms: 31_000, peak_rss_bytes: 629_145_600, decisions: 250 },
        { cpu_ms: 30_000, peak_rss_bytes: 612_368_384, decisions: 230 },
      ],
    },
    policy_workers: {
      workers: 1,
      queries: 480,
      cpu_ms: 36_000,
      w_enc_ms: 14_000,
      w_fwd_ms: 21_000,
      w_enc_cpu_ms: 13_800,
      w_fwd_cpu_ms: 20_500,
      per_process: [{ cpu_ms: 36_000, peak_rss_bytes: 452_984_832 }],
    },
    load: { validate_ms: 700, reduce_ms: 410, encode_ms: 640, validate_cpu_ms: 690, reduce_cpu_ms: 405, encode_cpu_ms: 630 },
  });
  const runMetricsWith = (change: (r: Record<string, unknown>) => void) => mutated(runMetrics, change);
  const leagueRunWith = (change: (r: Record<string, unknown>) => void) => mutated(leagueRun, change);
  const runConfigWith = (change: (c: Record<string, unknown>) => void) => mutated(runConfig, change);
  const runSection = (c: Record<string, unknown>, name: string) => c[name] as Record<string, unknown>;
  // ADR-010 erratum A11.2 (#1366): a Battle-only warm start with a KL anchor, the probe-damage/2 feature set that carries the threat rows, and `change` on the anchor.
  const threatening = (change: (anchor: Record<string, unknown>, c: Record<string, unknown>) => void) =>
    runConfigWith((c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/2", feature_set_hash: hexOf("c") } };
      const anchor: Record<string, unknown> = { kl_micro: 100000, schedule: { kind: "constant" } };
      runSection(c, "ppo").anchor = anchor;
      change(anchor, c);
    });
  // ADR-027 section 5 (#1153): a mixed-format run's config, and the records it writes. The open format differs from the
  // closed manifest in its format id and its rules hash; the manifests are listed in the order of their JCS bytes.
  const sheetRegimes = { open_format: "gen9championsvgc2026regmcbo3", closed_share_ppm: 500000, open_only_generations: 10, closed_sheet_source: "revealed-only/1" };
  // Public teams beside a generated dataset.
  const publicTeams = () => ({
    team_dataset: { path: ".tmp/datasets/train-v1", dataset_hash: hexOf("5") },
    public_teams: { path: "private-data/public-teams", snapshot_hash: hexOf("6"), share_permille: 300 } as Record<string, unknown>,
  });
  const withPublicTeams = (change: (named: Record<string, unknown>, c: Record<string, unknown>) => void) =>
    runConfigWith((c) => {
      Object.assign(c, publicTeams());
      change(c.public_teams as Record<string, unknown>, c);
    });
  const sheetRegimesWith = (change: (c: Record<string, unknown>) => void) =>
    runConfigWith((c) => {
      c.sheet_regimes = { ...sheetRegimes };
      change(c);
    });
  // ADR-031 erratum E31.1: the native battle backend entry and the experiment arm flag.
  const nativeBackend = { kind: "battle-native", backend_format: 1, backend_commit: "3b5315bc".padEnd(40, "0"), admission_hash: hexOf("a"), routing_format: 2, tier: "provisional" };
  const nativeBackendWith = (entry: Record<string, unknown>, arm: boolean | undefined) =>
    runConfigWith((c) => {
      runSection(c, "generation").backends = [entry];
      if (arm !== undefined) c.experiment_arm = arm;
    });
  // The probe beside the battle backend: `entries` with the candidate features, or without them.
  const nativeProbe = { kind: "probe-native", backend_format: 1, backend_commit: "3b5315bc".padEnd(40, "0"), admission_hash: hexOf("b") };
  const nativeBackendsWith = (entries: Record<string, unknown>[], features = true) =>
    runConfigWith((c) => {
      runSection(c, "generation").backends = entries;
      if (features) runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hexOf("c") } };
    });
  const nativeBattle = { ...nativeBackend, tier: "full" };
  // ADR-032 / E31.1: a generation of a run with a native battle backend; the counts of where its six games were played.
  const nativeRunConfigHash = await runConfigHash(nativeBackendWith(nativeBackend, true) as unknown as TrainingRunConfig);
  const nativeCounts = { native_games: 5, routed_games: 1, shadow_games: 2, divergences: 0, unadmitted_pair_games: 4, unadmitted_pair_sum: 310, shadow_unadmitted_games: 2 };
  const nativeLeagueRun = { ...leagueRun, run_config_hash: nativeRunConfigHash, native: nativeCounts };
  const exposureCounts = { ...nativeCounts, exposure_p_bound_ppb: 150_000_000, max_expected_contaminated: 1 };
  const openManifest = { ...record.manifest, format_id: sheetRegimes.open_format, format_rules_hash: hexOf("d") };
  const gameManifests = [record.manifest, openManifest].sort((a, b) => (jcs(a as unknown as Json) < jcs(b as unknown as Json) ? -1 : 1));
  const sheetRunConfigHash = await runConfigHash(sheetRegimesWith(() => undefined) as unknown as TrainingRunConfig);
  const sheetLeagueRun = {
    schema_version: 1,
    run_id: "tiny-run",
    run_config_hash: sheetRunConfigHash,
    generation: 11,
    seed_derivation: LEAGUE_SEED_DERIVATION,
    plan_hash: "b".repeat(64),
    pair_policy_id: pairId,
    games: 6,
    played: 6,
    forfeits: 0,
    episodes: 12,
    opponents: [
      { opponent_policy_id: pairId, games: 4 },
      { opponent_policy_id: "random-legal@tiny", games: 2 },
    ],
    regimes: { open: 2, closed: 4 },
    game_manifests: gameManifests,
  };
  // ADR-026 erratum E2 (#1291): a search-distilling run's two blocks, on a warm start with a value warm-up.
  // A run that starts from a stored generation of an earlier one.
  const startingFrom = (change?: (start: Record<string, unknown>, c: Record<string, unknown>) => void) =>
    runConfigWith((c) => {
      const start: Record<string, unknown> = {
        run_key: "earlier-run",
        run_config_hash: hexOf("6"),
        generation: 100,
        preview: hexOf("a"),
        battle: hexOf("b"),
        learner_state_hash: hexOf("7"),
        ancestry_hash: hexOf("8"),
        optimiser: "carried",
      };
      c.start_from = start;
      change?.(start, c);
    });
  const distilling = (edit?: (c: Record<string, unknown>) => void) =>
    runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      c.team_dataset = { path: ".tmp/datasets/train-v1", dataset_hash: hexOf("5") };
      runSection(c, "ppo").value_warmup = { generations: 2 };
      runSection(c, "ppo").search_distill = { coef_micro: 1000000, c_scale_micro: 4000000, min_spread_ppm: 20000, aggregate_generations: 4 };
      runSection(c, "generation").search_labels = { search_config_hash: hexOf("d"), label_share_ppm: 40000, start_generation: 3 };
      edit?.(c);
    });
  // ADR-021: a population block for the tiny run's PPO values (learning rate 1000, entropy 10000, 2 epochs, clip 200000).
  const range = (min: number, max: number) => ({ min, max });
  const populationBlock = (): Record<string, unknown> => ({
    members: 4,
    exploiters: 0,
    seats_per_member: 512,
    shares: { ladder_ppm: 500000, self_play_ppm: 250000, past_pool_ppm: 250000 },
    past_pool: { snapshot_every: 5, max_size: 32, max_past_per_member: 4, pfsp_power: 2, floor_ppm: 50000 },
    rating: { window: 3, calibration_pairs: 100, bootstrap_resamples: 1000 },
    selection: { ready_generations: 3, n_min: 96, margin_ppm: 50000, alpha_ppm: 50000, min_roots: 2 },
    explore: {
      bounds: {
        learning_rate_micro: range(500, 2000),
        entropy_coef_micro: range(5000, 20000),
        epochs: range(1, 4),
        clip_micro: range(100000, 300000),
        ladder_ppm: range(450000, 550000),
        self_play_ppm: range(200000, 300000),
        past_pool_ppm: range(200000, 300000),
      },
    },
    health: { clip_ppm: 500000, kl_ppm: 100000, forfeit_ppm: 50000 },
    exploiter: { reset_every: 10 },
  });
  const populated = (change: (population: Record<string, unknown>, c: Record<string, unknown>) => void) =>
    runConfigWith((c) => {
      const population = populationBlock();
      change(population, c);
      c.population = population;
    });
  const bounds = (population: Record<string, unknown>) => (population.explore as { bounds: Record<string, unknown> }).bounds;
  const cloneWith = (change: (c: Record<string, unknown>) => void) => mutated(cloneConfig, change);
  // ADR-010 erratum A13: clone.situation_weights; the encoder option and the feature set it reads are set per sample.
  const weighted = (weights: Record<string, unknown>, options: Record<string, unknown>) =>
    cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = options;
      runSection(c, "clone").situation_weights = weights;
    });
  const outcomeFeatures = { feature_set: "probe-outcome/1", feature_set_hash: hexOf("c") };

  const valid: Record<string, unknown> = {
    "engine-data/golden": engineData,
    "engine-data-2/golden": engineData2,
    "checkpoint-record/battle": checkpointRecord,
    "checkpoint-record/preview-fresh": recordWith((r) => {
      r.role = "preview";
      delete r.parent;
      r.league_opponents = [];
    }),
    "checkpoint-record/simulators": recordWith((r) => (r.simulators = nativeSimulators.slice(0, 1))),
    "checkpoint-record/own-model-check": checkedWith({}),
    "checkpoint-record/simulators-routing-2": recordWith((r) => (r.simulators = routedSimulators.slice(0, 1))),
    "checkpoint-record/exploiter": recordWith((r) => {
      r.lineage_id = "exploiter-of-main-0";
      r.exploiter_target = hexOf("2");
      r.league_opponents = [hexOf("2")];
    }),
    "team-vocabulary/golden": vocabulary,
    "role-set-table/golden": roleSets,
    "move-class-table/golden": moveClasses,
    "team-record/golden": teamRecord,
    "team-label-set/golden": labelSet,
    "team-generator-config/golden": generatorConfig,
    "team-generator-config/mixture": configWith((c) => (c.proposal = mixture())),
    "team-generator-config/mixture-usage": configWith((c) => (c.proposal = { ...mixture([{ ...mixtureRoleSets, share_permille: 200 }, mixtureUniform, mixtureUsage]), gates: gates({ p1_min_usage_permille: 950, p3_min_bits_usage: 16 }) })),
    "team-generator-config/mixture-gates": configWith((c) => (c.proposal = { ...mixture(), gates: gates() })),
    "team-dataset-manifest/golden": datasetManifest,
    "team-dataset-manifest/evaluation-only": datasetWith((d) => (d.evaluation_only = { d_team: 6, near_references: 2 })),
    "team-dataset-manifest/merged": datasetWith((d) => {
      d.merged_cells = [{ stratum: 7, cells: [7, 9] }];
      d.splits = [datasetManifest.splits[0], { split: "validation", teams: 3, cells: [{ stratum: 0, pilot_hits: 21_000, quota: 2 }, { stratum: 7, pilot_hits: 40, quota: 1 }] }];
    }),
    "team-snapshot-manifest/first": snapshot,
    "team-snapshot-manifest/extended": extendedSnapshot,
    "training-run-config/tiny": runConfig,
    "training-run-config/no-baselines": runConfigWith((c) => (runSection(c, "generation").baseline_games = [])),
    "training-run-config/target-kl": runConfigWith((c) => (runSection(c, "ppo").target_kl_micro = 20000)),
    "training-run-config/linear-schedule": runConfigWith(
      (c) => (runSection(c, "ppo").learning_rate_schedule = { kind: "linear", final_micro: 100, generations: 4 }),
    ),
    "training-run-config/entropy-linear": runConfigWith(
      (c) => (runSection(c, "ppo").entropy_schedule = { kind: "linear", final_micro: 0, generations: 4 }),
    ),
    "training-run-config/preview-bootstrap": runConfigWith((c) => (runSection(c, "ppo").preview_bootstrap_micro = 500000)),
    "training-run-config/preview-bootstrap-zero": runConfigWith((c) => (runSection(c, "ppo").preview_bootstrap_micro = 0)),
    "training-run-config/potential": runConfigWith((c) => (runSection(c, "ppo").shaping = { coef_micro: 1000000 })),
    "training-run-config/entropy-constant": runConfigWith((c) => (runSection(c, "ppo").entropy_schedule = { kind: "constant" })),
    "training-run-config/constant-schedule": runConfigWith((c) => (runSection(c, "ppo").learning_rate_schedule = { kind: "constant" })),
    "training-run-config/play-temperature": runConfigWith((c) => (runSection(c, "generation").play = { temperature_ppm: 500000 })),
    "training-run-config/inference-batched": runConfigWith((c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 2 })),
    "training-run-config/inference-gpu": runConfigWith((c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 2, device: "cuda" })),
    "training-run-config/learner-cuda-graphs": runConfigWith((c) => Object.assign(runSection(c, "learner"), { device: "cuda", cuda_graphs: true })),
    "training-run-config/damage-aware": runConfigWith((c) => {
      runSection(c, "generation").baseline_games = [
        { actor: "random-legal", policy_id: "random-legal@tiny", games: 2 },
        { actor: "actor-rule", policy_id: "actor-rule@tiny", games: 2 },
        { actor: "damage-aware", policy_id: "damage-aware@v1", games: 2 },
      ];
    }),
    "training-run-config/empty-options": runConfigWith((c) => {
      runSection(c, "model").options = {};
      runSection(runSection(c, "model"), "encoder").options = {};
    }),
    "training-run-config/candidate-matchup": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_matchup: true };
    }),
    "training-run-config/factored-preview": runConfigWith((c) => {
      runSection(c, "model").options = { factored_preview: true };
    }),
    "training-run-config/shared-trunk-warm-start-battle-only": runConfigWith((c) => {
      runSection(c, "model").options = { shared_trunk: true };
      c.warm_start = { battle: hexOf("b") };
    }),
    "training-run-config/shared-trunk": runConfigWith((c) => {
      runSection(c, "model").options = { shared_trunk: true };
    }),
    "training-run-config/separate-value": runConfigWith((c) => {
      runSection(c, "model").options = { separate_value: "network" };
    }),
    "training-run-config/uniform-kl-constant": runConfigWith((c) => {
      runSection(c, "ppo").uniform_kl = { coef_micro: 10000, schedule: { kind: "constant" } };
    }),
    "training-run-config/uniform-kl-linear": runConfigWith((c) => {
      runSection(c, "ppo").uniform_kl = { coef_micro: 10000, schedule: { kind: "linear", final_micro: 0, generations: 20 } };
    }),
    "training-run-config/mirrored-passes": runConfigWith((c) => {
      runSection(c, "ppo").mirrored_passes = { old_probability: "picture" };
    }),
    "training-run-config/aux-moves": runConfigWith((c) => {
      runSection(c, "model").options = { aux_move_head: true };
      runSection(c, "ppo").aux_moves = { coef_micro: 50000 };
    }),
    "training-run-config/aux-moves-warm-start": runConfigWith((c) => {
      runSection(c, "model").options = { aux_move_head: true };
      runSection(c, "ppo").aux_moves = { coef_micro: 50000 };
      runSection(c, "ppo").value_warmup = { generations: 2 };
      c.warm_start = { battle: hexOf("b") };
    }),
    "training-run-config/aux-opponent": runConfigWith((c) => {
      runSection(c, "model").options = { aux_opponent_heads: true };
      runSection(c, "ppo").aux_opponent = { action_micro: 50000, item_micro: 25000, ability_micro: 25000 };
    }),
    "training-run-config/aux-opponent-action-only": runConfigWith((c) => {
      runSection(c, "model").options = { aux_opponent_heads: true };
      runSection(c, "ppo").aux_opponent = { action_micro: 50000 };
    }),
    "training-run-config/aux-opponent-with-aux-moves-warm-start": runConfigWith((c) => {
      runSection(c, "model").options = { aux_move_head: true, aux_opponent_heads: true };
      runSection(c, "ppo").aux_moves = { coef_micro: 50000 };
      runSection(c, "ppo").aux_opponent = { action_micro: 50000, item_micro: 25000, ability_micro: 25000 };
      runSection(c, "ppo").value_warmup = { generations: 2 };
      c.warm_start = { battle: hexOf("b") };
    }),
    "training-run-config/policy-output-scale": runConfigWith((c) => {
      runSection(c, "model").options = { policy_output_scale_ppm: 10000 };
    }),
    "training-run-config/candidate-target": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_target: true };
    }),
    "training-run-config/recent-history": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { recent_history: true };
    }),
    "training-run-config/exact-volatiles": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { exact_volatiles: true };
    }),
    "training-run-config/candidate-features": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/candidate-features-2": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/2", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/candidate-features-3": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/3", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/candidate-features-belief": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage-belief/1", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/candidate-features-outcome": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/history-facts": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { history_facts: true };
    }),
    "training-run-config/history-facts-outcome": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { history_facts: true, candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/team-dataset": runConfigWith((c) => (c.team_dataset = { path: ".tmp/datasets/train-v1", dataset_hash: hexOf("5") })),
    "training-run-config/public-teams": withPublicTeams(() => undefined),
    "training-run-config/public-teams-weights": withPublicTeams((p) => (p.source_weights = [{ source_id: "league-a", weight: 4 }, { source_id: "league-b", weight: 1 }])),
    "training-run-config/warm-start": runConfigWith((c) => (c.warm_start = { preview: hexOf("a"), battle: hexOf("b") })),
    "training-run-config/start-from": startingFrom(),
    "training-run-config/start-from-same-games": startingFrom((_start, c) => (runSection(c, "seeds").games_key = "both-branches")),
    "training-run-config/start-from-fresh-optimiser": startingFrom((start) => (start.optimiser = "fresh")),
    "training-run-config/search-distill": distilling(),
    "training-run-config/value-warmup": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").value_warmup = { generations: 2 };
    }),
    "training-run-config/anchor-constant": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").anchor = { kl_micro: 100000, schedule: { kind: "constant" } };
    }),
    "training-run-config/anchor-linear": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").value_warmup = { generations: 2 };
      runSection(c, "ppo").anchor = { kl_micro: 100000, schedule: { kind: "linear", final_micro: 0, generations: 10 } };
    }),
    "training-run-config/imitation-constant": runConfigWith((c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(c, "ppo").imitation = { training_set_hash: hexOf("e"), coef_micro: 100000, share_ppm: 250000, schedule: { kind: "constant" } };
    }),
    "training-run-config/imitation-linear": runConfigWith((c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(c, "ppo").value_warmup = { generations: 2 };
      runSection(c, "ppo").imitation = { training_set_hash: hexOf("e"), coef_micro: 100000, share_ppm: 250000, schedule: { kind: "linear", final_micro: 0, generations: 10 } };
    }),
    "training-run-config/anchor-threatened": threatening((a) => (a.threatened = { kl_micro: 1000000, schedule: { kind: "constant" } })),
    "training-run-config/anchor-threatened-only": threatening((a, c) => {
      runSection(c, "ppo").value_warmup = { generations: 2 };
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: hexOf("c") } };
      a.kl_micro = 0;
      a.schedule = { kind: "constant" };
      a.threatened = { kl_micro: 1000000, schedule: { kind: "linear", final_micro: 0, generations: 10 } };
    }),
    "training-run-config/population": populated(() => {}),
    "training-run-config/population-single": populated((p) => {
      p.members = 1;
      p.shares = { ladder_ppm: 0, self_play_ppm: 750000, past_pool_ppm: 250000 };
      (p.selection as Record<string, unknown>).min_roots = 1;
      bounds(p).ladder_ppm = range(0, 0);
      bounds(p).self_play_ppm = range(700000, 800000);
    }),
    "training-run-config/population-warm-start-battle-only": populated((_p, c) => (c.warm_start = { battle: hexOf("b") })),
    "training-run-config/imitation-population": populated((_p, c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(c, "ppo").imitation = { training_set_hash: hexOf("e"), coef_micro: 100000, share_ppm: 250000, schedule: { kind: "constant" } };
    }),
    "training-run-config/population-member-ppo-exploiters": populated((p, c) => {
      p.exploiters = 2;
      runSection(c, "ppo").target_kl_micro = 20000;
      bounds(p).target_kl_micro = range(10000, 40000);
      p.member_ppo = [
        { member: 1, learning_rate_micro: 700, epochs: 3 },
        { member: 3, entropy_coef_micro: 15000, clip_micro: 250000, target_kl_micro: 30000 },
      ];
    }),
    "training-run-config/warm-start-battle-only": runConfigWith((c) => (c.warm_start = { battle: hexOf("b") })),
    "training-run-config/battle-only-warmup-anchor": runConfigWith((c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(c, "ppo").value_warmup = { generations: 2 };
      runSection(c, "ppo").anchor = { kl_micro: 100000, schedule: { kind: "constant" } };
    }),
    "clone-run-config/tiny": cloneConfig,
    "clone-run-config/empty-options": cloneWith((c) => {
      runSection(c, "model").options = {};
      runSection(runSection(c, "model"), "encoder").options = {};
    }),
    "clone-run-config/candidate-matchup": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_matchup: true };
    }),
    "clone-run-config/factored-preview": cloneWith((c) => {
      runSection(c, "model").options = { factored_preview: true };
    }),
    "clone-run-config/shared-trunk": cloneWith((c) => {
      runSection(c, "model").options = { shared_trunk: true };
    }),
    "clone-run-config/separate-value": cloneWith((c) => {
      runSection(c, "model").options = { separate_value: "network" };
    }),
    "clone-run-config/aux-move-head": cloneWith((c) => {
      runSection(c, "model").options = { aux_move_head: true };
    }),
    "clone-run-config/aux-opponent-heads": cloneWith((c) => {
      runSection(c, "model").options = { aux_opponent_heads: true };
    }),
    "clone-run-config/policy-output-scale": cloneWith((c) => {
      runSection(c, "model").options = { policy_output_scale_ppm: 10000 };
    }),
    "clone-run-config/candidate-target": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_target: true };
    }),
    "clone-run-config/recent-history": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { recent_history: true };
    }),
    "clone-run-config/exact-volatiles": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { exact_volatiles: true };
    }),
    "clone-run-config/candidate-features": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hexOf("c") } };
    }),
    "clone-run-config/candidate-features-2": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/2", feature_set_hash: hexOf("c") } };
    }),
    "clone-run-config/candidate-features-3": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/3", feature_set_hash: hexOf("c") } };
    }),
    "clone-run-config/candidate-features-belief": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage-belief/1", feature_set_hash: hexOf("c") } };
    }),
    "clone-run-config/candidate-features-outcome": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: hexOf("c") } };
    }),
    "clone-run-config/history-facts": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { history_facts: true };
    }),
    "clone-run-config/history-facts-outcome": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { history_facts: true, candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: hexOf("c") } };
    }),
    "clone-run-config/situation-weights": weighted({ streak_ppm: 5000000, threatened_ppm: 2000000 }, { recent_history: true, candidate_features: outcomeFeatures }),
    "clone-run-config/situation-weights-streak-only": weighted({ streak_ppm: 5000000 }, { recent_history: true }),
    "clone-run-config/no-holdout": cloneWith((c) => (runSection(c, "clone").holdout = { key: "d".repeat(64), ppm: 0 })),
    "run-metrics/cpu": runMetrics,
    "run-metrics/cuda": runMetricsWith((r) => {
      r.device = "cuda";
      r.peak_accelerator_memory_bytes = 3_221_225_472;
    }),
    "run-metrics/cuda-memory": runMetricsWith((r) => {
      r.device = "cuda";
      r.peak_accelerator_memory_bytes = 3_221_225_472;
      r.peak_accelerator_reserved_bytes = 4_294_967_296;
      r.peak_rss_bytes = { driver: 2_147_483_648, game_process: 629_145_600, policy_worker: 452_984_832 };
    }),
    "run-metrics/device-memory": runMetricsWith((r) => {
      r.device = "cuda";
      r.peak_accelerator_memory_bytes = 3_221_225_472;
      r.peak_accelerator_reserved_bytes = 4_294_967_296;
      r.device_memory_at_end = { in_use: 7_516_192_768, total: 17_179_869_184 };
    }),
    "run-metrics/learner-passes": runMetricsWith((r) => {
      r.learner_passes = {
        battle: { store: "held", passes: 32, candidates: 37_824, padded_candidates: 175_616, width_median: 342, width_max: 530, mean_median: 78, mean_max: 91 },
        preview: { store: "too_big", passes: 4, candidates: 11_520, padded_candidates: 11_520, width_median: 360, width_max: 360, mean_median: 360, mean_max: 360 },
      };
    }),
    "run-metrics/early-load": runMetricsWith((r) => {
      const loaded = { missing: 9, unfinished: 2, changed: 0, refused: 0, limit: 0, worker: 1, apart: 0 };
      r.early_load = { episodes: 1280, used: 1268, loaded, held_bytes: 764_411_904, limit_bytes: 4_294_967_296, workers: 4, cpu_ms: 151_000 };
    }),
    "run-metrics/learner-shared-parts": runMetricsWith((r) => (r.learner_shared_parts = true)),
    "run-metrics/rss-only": runMetricsWith((r) => (r.peak_rss_bytes = { driver: 1_073_741_824 })),
    "run-metrics/profile": runMetricsWith((r) => (r.profile = profileSample())),
    "run-metrics/tensor-audit": runMetricsWith((r) => (r.tensor_audit = { mode: "full", checked: 480, mismatched: 0, ms: 1250 })),
    "run-metrics/sheet-cost": runMetricsWith((r) => (r.sheet_cost = { blocks: 960, play_ms: 8200, writer_ms: 6100, load_ms: 410, total_ms: 14_710, episodes: 16, rebuilt_episodes: 1 })),
    "run-metrics/sheet-blocks": runMetricsWith((r) => (r.sheet_blocks = { decisions: 480, recomputed: 480, ms: 6100 })),
    "run-metrics/sheet-blocks-scenarios": runMetricsWith((r) => (r.sheet_blocks = { decisions: 480, recomputed: 480, ms: 4100, scenarios: { skipped: 900, replayed: 20 } })),
    "run-metrics/inference-divergence": runMetricsWith((r) => (r.inference_divergence = { max_batch: 2, decisions: 2000, sampled: 256, differing: 3, max_prior_diff_ppm: 41, target_met: true })),
    "run-metrics/inference-device": runMetricsWith((r) => {
      r.inference_divergence = { max_batch: 2, device: "cuda", decisions: 2000, sampled: 256, differing: 5, max_prior_diff_ppm: 63, target_met: true };
      r.inference_device = { device: "cuda", workers: 4, device_batches: 900, cpu_batches: 30, allocation_fallbacks: 1, forced: false };
    }),
    "run-metrics/seeded-pair": runMetricsWith((r) => {
      r.generation = 0;
      r.phase_ms = { play: 0, write: 95, load: 0, train: 0, seal: 60 };
      r.counts = { games: 0, decisions: 0, optimiser_steps: 0 };
      r.per_hour = { games: 0, decisions: 0, optimiser_steps: 0 };
    }),
    "league-run-record/tiny": leagueRun,
    "league-run-record/self-play-only": leagueRunWith((r) => {
      r.games = 4;
      r.played = 4;
      r.forfeits = 0;
      delete r.forfeit_causes;
      r.episodes = 8;
      r.opponents = [{ opponent_policy_id: pairId, games: 4 }];
    }),
    "league-run-record/damage-aware": damageRun,
    "league-run-record/sheet-regimes": sheetLeagueRun,
    "league-run-record/native": nativeLeagueRun,
    "league-run-record/native-exposure": { ...nativeLeagueRun, native: exposureCounts },
    // One native game skipped for a reader capacity refusal: neither played nor forfeited, and no Episode (played + forfeits + skips = games).
    "league-run-record/native-refused-choice": { ...nativeLeagueRun, played: 4, episodes: 8, refused_choice_skips: 1 },
    "league-run-record/native-skipped": { ...nativeLeagueRun, played: 4, episodes: 8, reader_capacity_skips: 1 },
    // A game on Showdown is skipped for the encoder's capacity too, so these skips are not bounded by the native games.
    "league-run-record/routed-skipped": { ...nativeLeagueRun, played: 4, episodes: 8, reader_capacity_skips: 1, native: { ...nativeCounts, native_games: 0, routed_games: 6, shadow_games: 0, unadmitted_pair_games: 0, unadmitted_pair_sum: 0, shadow_unadmitted_games: 0 } },
    "training-run-config/sheet-regimes": sheetRegimesWith(() => undefined),
    "training-run-config/candidate-features-4": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/4", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/candidate-features-sheet": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage-sheet/1", feature_set_hash: hexOf("c") }, opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hexOf("d") } };
    }),
    "training-run-config/native-backend-arm": nativeBackendWith(nativeBackend, true),
    "training-run-config/native-backend-full": nativeBackendWith({ ...nativeBackend, tier: "full" }, undefined),
    "training-run-config/native-backend-probe": nativeBackendsWith([nativeBattle, nativeProbe]),
    "training-run-config/native-backend-format-1": nativeBackendWith({ kind: "battle-native", backend_format: 1, backend_commit: "3b5315bc".padEnd(40, "0"), admission_hash: hexOf("a"), tier: "provisional" }, undefined),
    "checkpoint-record/game-manifests": recordWith((r) => (r.game_manifests = gameManifests)),
    "league-run-record/damage-aware-refusals": damageEntryWith((e) => (e.counts = { ...baselineCounts, probe_refusals: 4 })),
    "league-run-record/mixed-causes": leagueRunWith((r) => {
      r.games = 8;
      r.played = 5;
      r.forfeits = 3;
      r.forfeit_causes = [{ cause: "crash", count: 1 }, { cause: "latency_overrun", count: 2 }];
      r.opponents = [{ opponent_policy_id: pairId, games: 6 }, { opponent_policy_id: "random-legal@tiny", games: 2 }];
    }),
    "training-example/preview": exampleOf("preview"),
    "training-example/battle": exampleOf("battle"),
    "training-example/legacy-battle": legacyExample,
    "training-set/league": training.set,
    "training-set/legacy": legacySet,
    "training-set/native-routed": { ...training.set, behaviour_policy_id: `policy:${hexOf("6")}`, routed_behaviour_policy_id: `policy:${hexOf("7")}` },
    "evaluation-run-manifest/sealed": sealedManifest,
    "evaluation-run-manifest/open-empty": { schema_version: 1, run_id: "eval-run-2", sealed: false, episode_hashes: [] },
    "request-identity/a1": identity,
    "request-identity/server": { ...identity, rqid: 5 },
    "legal-choice-set/preview": legal,
    "decision-context/battle": context,
    "engine-request/preview": preview.request,
    "engine-request/turn": turn.request,
    "engine-request/force-switch": force.request,
    "player-channel-log/p1": { schema_version: 1, data_class: "synthetic", player: "p1", lines: record.channels.p1 },
    "private-team-spec/synthetic": team,
    "version-manifest/golden": record.manifest,
    "preview-observation/p1": previewObservation,
    "battle-observation/p1": battleObservation,
    "policy-query/battle": battleQuery,
    "policy-query/preview": previewQuery,
    "policy-query/battle-a2": battleQueryA2,
    // ADR-023 §1: the optional play temperature and threshold truncation of a sample query.
    "policy-query/battle-tempered": queryOf("battle", { ...sampleBy, temperature_ppm: 500000 }),
    "policy-query/battle-threshold": queryOf("battle", { ...sampleBy, temperature_ppm: 300000, truncation: { kind: "threshold", min_ppm: 30000 } }),
    // ADR-022 section 3: the optional candidate_features (absent in every sample above, so their digests are unchanged).
    "policy-query/battle-features": withFeatures(battleQuery, featureRows),
    "policy-query/preview-features": withFeatures(previewQuery, []),
    // ADR-022 erratum E-22.3.2: probe-damage/2 adds the four arrays (a /1 value keeps its bytes).
    "policy-query/battle-features-2": with2(battleQuery),
    "policy-query/preview-features-2": { ...previewQuery, candidate_features: { ...feature2Ref, rows: [], threats: [], speeds: [], own_priorities: [], foe_priorities: [] } },
    "training-example/battle-features-2": example2(),
    // ADR-022: probe-damage/3 adds belief_threats to the four arrays.
    "policy-query/battle-features-3": with3(battleQuery),
    "policy-query/preview-features-3": { ...previewQuery, candidate_features: { ...feature3Ref, rows: [], threats: [], speeds: [], own_priorities: [], foe_priorities: [], belief_threats: [] } },
    "training-example/battle-features-3": example3(),
    "policy-query/battle-features-3-refused": with3(battleQuery, { belief_threats: [], belief_threats_refused: "evidence_has_no_support" }),
    "training-example/battle-features-3-refused": example3({ belief_threats: [], belief_threats_refused: "reader_flagged" }),
    // ADR-022 erratum E-22.5.3: probe-outcome/1 adds outcomes to the four arrays; the reason history_unknown is its alone.
    "policy-query/battle-features-outcome": withOutcome(battleQuery),
    "policy-query/preview-features-outcome": { ...previewQuery, candidate_features: { ...featureOutcomeRef, rows: [], threats: [], speeds: [], own_priorities: [], foe_priorities: [], outcomes: [] } },
    "training-example/battle-features-outcome": exampleOutcome(),
    "training-example/battle-features": featuresOnExample(featureRows),
    "policy-query/battle-evaluate": evalQuery,
    "policy-query/battle-evaluate-pick": queryOf("battle", { kind: "evaluate", pick: { u: 4503599627370496, temperature_ppm: 500000, truncation: { kind: "threshold", min_ppm: 30000 } } }),
    "policy-query/battle-evaluate-pick-plain": queryOf("battle", { kind: "evaluate", pick: { u: 9007199254740991 } }),
    "policy-query/preview-evaluate": queryOf("preview", { kind: "evaluate" }),
    "policy-query/battle-features-evaluate": withFeatures(evalQuery, featureRows),
    "policy-query/battle-value": valueQuery,
    "evaluation-reply/value": valueOf(620000),
    // ADR-027 section 2, ADR-025 erratum E4: the optional opponent_sheet (absent in every sample above, so their digests are unchanged).
    "opponent-sheet/belief": beliefSheet,
    "opponent-sheet/refused": sheetOf("belief", unknownSlot, { refusal: "disguise_unsettled" }),
    "opponent-sheet/revealed-only": sheetOf("revealed-only", revealedOnlySlot),
    "opponent-sheet/engine-sheet": sheetOf("engine-sheet", exactSlot),
    "opponent-sheet/oracle-diagnostic": sheetOf("oracle-diagnostic", exactSlot),
    "policy-query/battle-opponent-sheet": { ...battleQuery, opponent_sheet: beliefSheet },
    "policy-query/battle-opponent-sheet-oracle": { ...battleQuery, opponent_sheet: sheetOf("oracle-diagnostic", exactSlot) },
    "training-example/battle-search-target": targetOf(() => {}),
    "training-set/search-labels": labelsSet(),
    "training-example/battle-opponent-sheet": { ...exampleOf("battle"), opponent_sheet: beliefSheet },
    "evaluation-reply/evaluation": evaluationOf(priorOf(battleQuery.candidates.length), 620000),
    "evaluation-reply/evaluation-choice": withChoice(evaluationOf(priorOf(battleQuery.candidates.length), 620000), "move 1"),
    "evaluation-reply/value-out-of-unit": evaluationOf(priorOf(battleQuery.candidates.length), -150000),
    "evaluation-reply/invalid-query": replyOf({ kind: "error", error: "invalid_query", detail: "the query's identity differs from its observation's identity" }),
    "evaluation-reply/encoder-capacity": replyOf({ kind: "error", error: "invalid_query", detail: "the encoder has no place for what the game has shown", cause: "encoder_capacity" }),
    "policy-reply/encoder-capacity": replyOf({ kind: "error", error: "invalid_query", detail: "the encoder has no place for what the game has shown", cause: "encoder_capacity" }),
    "policy-reply/recommendation": replyOf({ kind: "recommendation", recommendation }),
    "policy-reply/unsupported-candidate": replyOf({ kind: "error", error: "unsupported_candidate", detail: "a candidate has a shape the worker does not know" }),
    "policy-reply/invalid-query": replyOf({ kind: "error", error: "invalid_query", detail: "the query's identity differs from its observation's identity" }),
    "policy-handshake/hello": hello,
    "policy-handshake/ready": ready,
    "policy-handshake/ready-features": readyWith((m) => (m.feature_set = featureSetRef)),
    "policy-handshake/ready-features-2": readyWith((m) => (m.feature_set = feature2Ref)),
    "policy-handshake/ready-features-3": readyWith((m) => (m.feature_set = feature3Ref)),
    "policy-handshake/ready-features-outcome": readyWith((m) => (m.feature_set = featureOutcomeRef)),
    "policy-handshake/ready-sheet": readyWith((m) => (m.opponent_sheet = sheetSetRef)),
    "policy-handshake/ready-value-query": readyWith((m) => (m.value_query = true)),
    "policy-handshake/hello-inference": helloWith((m) => (m.inference = { kind: "batched", max_batch: 2 })),
    "policy-handshake/ready-inference": readyWith((m) => (m.inference = { kind: "batched", max_batch: 2 })),
    "policy-handshake/hello-inference-gpu": helloWith((m) => (m.inference = { kind: "batched", max_batch: 2, device: "cuda" })),
    "policy-handshake/ready-inference-gpu": readyWith((m) => (m.inference = { kind: "batched", max_batch: 2, device: "cuda" })),
    "training-run-config/opponent-sheet": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { opponent_sheet: sheetSetRef };
    }),
    "clone-run-config/opponent-sheet": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { opponent_sheet: sheetSetRef };
    }),
    "recommendation/in-budget": {
      schema_version: 1,
      identity,
      choice: "move 1 1, move 1 2",
      source_policy_id: "first-legal@golden",
      elapsed_ms: 3,
      deadline_outcome: "in_budget",
    },
    "episode/p1": episode,
    "episode/league": leagueEpisode,
    "episode/evaluation-sealed": sealedEpisode,
    "episode/own-waiting-switch": waitingEpisode,
  };
  // Schema-valid, refused by readEpisode (the sparring rule and the class rule).
  // No valid sparring sample exists: it must be private, and the data-class
  // guard refuses a committed "data_class": "private".
  const readerInvalid: Record<string, unknown> = {
    // Schema-valid, refused by the opponent_sheet reader rules (ADR-027 section 2; the TS and Python readers agree).
    "opponent-sheet/unsorted-entries": sheetWith((slot) => (field(slot, "item").entries = [{ id: null, ppm: 300000 }, { id: "ix", ppm: 600000 }])),
    "opponent-sheet/duplicate-entry": sheetWith((slot) => (field(slot, "ability").entries = [{ id: "a1", ppm: 500000 }, { id: "a1", ppm: 500000 }])),
    "opponent-sheet/other-ppm-wrong": sheetWith((slot) => (field(slot, "item").other_ppm = 99999)),
    "opponent-sheet/revealed-two-entries": sheetWith((slot) => {
      field(slot, "ability").entries = [{ id: "a1", ppm: 600000 }, { id: "a2", ppm: 400000 }];
    }),
    "opponent-sheet/unknown-with-entries": sheetWith((slot) => (field(slot, "nature").source = "unknown")),
    "opponent-sheet/belief-sheet-source": sheetWith((slot) => (field(slot, "item").source = "sheet")),
    "opponent-sheet/refusal-not-unknown": mutated(sheetOf("belief", unknownSlot, { refusal: "reader_flagged" }), (b) => ((b.slots as Record<string, unknown>[])[0] as Record<string, unknown>).brought_ppm = 1),
    "opponent-sheet/refusal-on-sheet": mutated(sheetOf("engine-sheet", exactSlot), (b) => ((b.source as Record<string, unknown>).refusal = "reader_flagged")),
    "opponent-sheet/engine-sheet-predicted-field": sheetWith((slot) => (field(slot, "item").source = "predicted"), sheetOf("engine-sheet", exactSlot)),
    "opponent-sheet/revealed-only-predicted": sheetWith((slot) => (field(slot, "item").source = "predicted"), sheetOf("revealed-only", revealedOnlySlot)),
    "opponent-sheet/slots-known-over-certain": sheetWith((slot) => (field(slot, "moves").slots_known = 2)),
    "opponent-sheet/brought-unknown-nonzero": sheetWith((slot) => (slot.brought_source = "unknown")),
    "policy-query/opponent-sheet-unsorted": { ...battleQuery, opponent_sheet: sheetWith((slot) => (field(slot, "item").entries = [{ id: null, ppm: 300000 }, { id: "ix", ppm: 600000 }])) },
    "training-example/opponent-sheet-other-wrong": { ...exampleOf("battle"), opponent_sheet: sheetWith((slot) => (field(slot, "item").other_ppm = 99999)) },
    // Schema-valid, refused by the CheckpointRecord reader: the arrays are sorted and unique, and no id refers to the record itself.
    "checkpoint-record/own-model-check-another-engine": checkedWith({ backend_commit: "2".repeat(40) }),
    "checkpoint-record/own-model-check-another-pin": checkedWith({ showdown_commit: "3".repeat(40) }),
    "checkpoint-record/own-model-check-another-ledger": checkedWith({ admission_hash: hexOf("b") }),
    "checkpoint-record/simulators-unsorted": recordWith((r) => (r.simulators = [...nativeSimulators].reverse())),
    "checkpoint-record/simulators-routed-unsorted": recordWith((r) => (r.simulators = [...routedSimulators].reverse())),
    "checkpoint-record/simulators-duplicate": recordWith((r) => (r.simulators = [nativeSimulators[0], nativeSimulators[0]])),
    "checkpoint-record/unsorted-league-opponents": recordWith((r) => (r.league_opponents = [hexOf("4"), hexOf("3")])),
    // Schema-valid, refused by the TrainingRunConfig reader: the model, encoder and baseline rules the profile cannot say.
    "training-run-config/heads-do-not-divide-width": runConfigWith((c) => (runSection(c, "model").n_heads = 3)),
    "training-run-config/picks-exceed-team": runConfigWith((c) => {
      const encoder = runSection(runSection(c, "model"), "encoder");
      encoder.max_team = 3;
      encoder.max_picks = 4;
    }),
    "training-run-config/duplicate-baseline": runConfigWith((c) => {
      const games = runSection(c, "generation");
      games.baseline_games = [...(games.baseline_games as unknown[]), ...(games.baseline_games as unknown[])];
    }),
    "training-run-config/public-teams-no-dataset": withPublicTeams((_p, c) => delete c.team_dataset),
    "training-run-config/public-teams-population": populated((_p, c) => Object.assign(c, publicTeams())),
    "training-run-config/public-teams-search-labels": distilling((c) => Object.assign(c, publicTeams())),
    "training-run-config/public-teams-weights-unsorted": withPublicTeams((p) => (p.source_weights = [{ source_id: "league-b", weight: 1 }, { source_id: "league-a", weight: 4 }])),
    "training-run-config/public-teams-weights-repeated": withPublicTeams((p) => (p.source_weights = [{ source_id: "league-a", weight: 1 }, { source_id: "league-a", weight: 4 }])),
    "training-run-config/sheet-regimes-same-format": sheetRegimesWith((c) => ((c.sheet_regimes as Record<string, unknown>).open_format = SAMPLE_FORMAT)),
    "training-run-config/candidate-features-sheet-alone": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage-sheet/1", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/native-backend-probe-without-features": nativeBackendsWith([nativeBattle, nativeProbe], false),
    "training-run-config/native-backend-probe-alone": nativeBackendsWith([nativeProbe]),
    "training-run-config/native-backend-probe-first": nativeBackendsWith([nativeProbe, nativeBattle]),
    "training-run-config/native-backend-two-battles": nativeBackendsWith([nativeBattle, { ...nativeBattle, admission_hash: hexOf("d") }]),
    "training-run-config/native-backend-provisional-format-2": nativeBackendWith(nativeBackend, undefined),
    "training-run-config/sheet-regimes-belief-source": sheetRegimesWith((c) => ((c.sheet_regimes as Record<string, unknown>).closed_sheet_source = "belief")),
    "training-run-config/sheet-regimes-opponent-sheet": sheetRegimesWith((c) => (runSection(runSection(c, "model"), "encoder").options = { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hexOf("c") } })),
    "training-run-config/sheet-regimes-population": populated((_p, c) => (c.sheet_regimes = { ...sheetRegimes })),
    "league-run-record/native-exposure-max-wrong": mutated(nativeLeagueRun, (r) => (r.native = { ...exposureCounts, max_expected_contaminated: 2 })),
    "league-run-record/native-exposure-half": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, exposure_p_bound_ppb: 150_000_000 })),
    "league-run-record/refused-skips-do-not-sum": mutated(nativeLeagueRun, (r) => (r.refused_choice_skips = 2)),
    "league-run-record/skips-do-not-sum": mutated(nativeLeagueRun, (r) => (r.reader_capacity_skips = 2)),
    "league-run-record/refused-skips-exceed-native": mutated(nativeLeagueRun, (r) => {
      r.played = 4;
      r.episodes = 8;
      r.refused_choice_skips = 1;
      r.native = { ...nativeCounts, native_games: 0, routed_games: 6, shadow_games: 0, unadmitted_pair_games: 0, unadmitted_pair_sum: 0, shadow_unadmitted_games: 0 };
    }),
    "league-run-record/native-games-do-not-sum": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, routed_games: 2 })),
    "league-run-record/native-shadow-exceeds-native": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, shadow_games: 6, routed_games: 1 })),
    "league-run-record/native-divergences-exceed-shadow": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, divergences: 3 })),
    "league-run-record/native-unadmitted-exceeds-native": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, unadmitted_pair_games: 6 })),
    "league-run-record/native-shadow-unadmitted-exceeds": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, shadow_unadmitted_games: 3 })),
    "league-run-record/native-sum-below-games": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, unadmitted_pair_sum: 3 })),
    "league-run-record/native-sum-without-games": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, unadmitted_pair_games: 0, shadow_unadmitted_games: 0 })),
    "league-run-record/regimes-do-not-sum": mutated(sheetLeagueRun, (r) => (r.regimes = { open: 2, closed: 3 })),
    "league-run-record/regimes-without-manifests": mutated(sheetLeagueRun, (r) => delete r.game_manifests),
    "league-run-record/manifests-unsorted": mutated(sheetLeagueRun, (r) => (r.game_manifests = [...gameManifests].reverse())),
    "checkpoint-record/game-manifests-unsorted": recordWith((r) => (r.game_manifests = [...gameManifests].reverse())),
    "checkpoint-record/game-manifests-lack-manifest": recordWith((r) => (r.game_manifests = [openManifest])),
    "training-run-config/warm-start-same-id": runConfigWith((c) => (c.warm_start = { preview: hexOf("a"), battle: hexOf("a") })),
    "training-run-config/same-games-no-start": runConfigWith((c) => (runSection(c, "seeds").games_key = "both-branches")),
    "training-run-config/start-from-same-id": startingFrom((start) => (start.preview = start.battle)),
    "training-run-config/start-from-warm-start": startingFrom((_start, c) => (c.warm_start = { battle: hexOf("b") })),
    "training-run-config/start-from-population": startingFrom((_start, c) => (c.population = populationBlock())),
    // Schema-valid, refused by the CloneRunConfig reader: the model rules the profile cannot say.
    "training-run-config/shared-trunk-warm-start": runConfigWith((c) => {
      runSection(c, "model").options = { shared_trunk: true };
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
    }),
    "training-run-config/mirrored-passes-warm-start": runConfigWith((c) => {
      runSection(c, "ppo").mirrored_passes = { old_probability: "picture" };
      c.warm_start = { battle: hexOf("b") };
    }),
    "training-run-config/mirrored-passes-shared-trunk": runConfigWith((c) => {
      runSection(c, "ppo").mirrored_passes = { old_probability: "picture" };
      runSection(c, "model").options = { shared_trunk: true };
    }),
    "training-run-config/mirrored-passes-threat-rows": runConfigWith((c) => {
      runSection(c, "ppo").mirrored_passes = { old_probability: "picture" };
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/2", feature_set_hash: hexOf("2") } };
    }),
    "training-run-config/mirrored-passes-illusion": runConfigWith((c) => {
      runSection(c, "ppo").mirrored_passes = { old_probability: "picture" };
      runSection(c, "generation").excluded_abilities = [];
    }),
    "training-run-config/mirrored-passes-three-picks": runConfigWith((c) => {
      runSection(c, "ppo").mirrored_passes = { old_probability: "picture" };
      runSection(runSection(c, "model"), "encoder").max_picks = 3;
    }),
    "training-run-config/mirrored-passes-played-target-kl": runConfigWith((c) => {
      Object.assign(runSection(c, "ppo"), { mirrored_passes: { old_probability: "played" }, target_kl_micro: 10000 });
    }),
    "training-run-config/aux-moves-no-head": runConfigWith((c) => {
      runSection(c, "ppo").aux_moves = { coef_micro: 50000 };
    }),
    "training-run-config/aux-move-head-no-term": runConfigWith((c) => {
      runSection(c, "model").options = { aux_move_head: true };
    }),
    "training-run-config/aux-opponent-no-heads": runConfigWith((c) => {
      runSection(c, "ppo").aux_opponent = { action_micro: 50000 };
    }),
    "training-run-config/aux-opponent-heads-no-term": runConfigWith((c) => {
      runSection(c, "model").options = { aux_opponent_heads: true };
    }),
    "training-run-config/aux-opponent-empty": runConfigWith((c) => {
      runSection(c, "model").options = { aux_opponent_heads: true };
      runSection(c, "ppo").aux_opponent = {};
    }),
    "training-run-config/potential-search-distill": distilling((c) => (runSection(c, "ppo").shaping = { coef_micro: 1000000 })),
    "training-run-config/search-distill-labels-only": distilling((c) => delete runSection(c, "ppo").search_distill),
    "training-run-config/search-distill-config-only": distilling((c) => delete runSection(c, "generation").search_labels),
    "training-run-config/search-distill-no-warm-start": distilling((c) => {
      delete c.warm_start;
      delete runSection(c, "ppo").value_warmup;
    }),
    "training-run-config/search-distill-no-value-warmup": distilling((c) => delete runSection(c, "ppo").value_warmup),
    "training-run-config/search-distill-start-in-warmup": distilling((c) => (runSection(c, "generation").search_labels = { search_config_hash: hexOf("d"), label_share_ppm: 40000, start_generation: 2 })),
    "training-run-config/search-distill-opponent-sheet": distilling((c) => {
      runSection(runSection(c, "model"), "encoder").options = { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/search-distill-features-2": distilling((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/2", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/search-distill-population": distilling((c) => {
      c.warm_start = { battle: hexOf("b") };
      c.population = populationBlock();
    }),
    "training-run-config/search-distill-no-team-dataset": distilling((c) => delete c.team_dataset),
    "training-run-config/value-warmup-no-warm-start": runConfigWith((c) => (runSection(c, "ppo").value_warmup = { generations: 2 })),
    "training-run-config/anchor-no-warm-start": runConfigWith((c) => (runSection(c, "ppo").anchor = { kl_micro: 100000, schedule: { kind: "constant" } })),
    "training-run-config/imitation-no-warm-start": runConfigWith((c) => (runSection(c, "ppo").imitation = { training_set_hash: hexOf("e"), coef_micro: 100000, share_ppm: 250000, schedule: { kind: "constant" } })),
    "training-run-config/anchor-zero-kl": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").anchor = { kl_micro: 0, schedule: { kind: "constant" } };
    }),
    "training-run-config/anchor-threatened-no-features": threatening((a, c) => {
      a.threatened = { kl_micro: 1000000, schedule: { kind: "constant" } };
      delete runSection(runSection(c, "model"), "encoder").options;
    }),
    "training-run-config/anchor-threatened-features-1": threatening((a, c) => {
      a.threatened = { kl_micro: 1000000, schedule: { kind: "constant" } };
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/population-warm-start-both": populated((_p, c) => (c.warm_start = { preview: hexOf("a"), battle: hexOf("b") })),
    "training-run-config/population-shares-sum": populated((p) => (p.shares = { ladder_ppm: 500000, self_play_ppm: 250000, past_pool_ppm: 200000 })),
    "training-run-config/population-roots-exceed-members": populated((p) => ((p.selection as Record<string, unknown>).min_roots = 5)),
    "training-run-config/population-past-over-pool": populated((p) => ((p.past_pool as Record<string, unknown>).max_past_per_member = 33)),
    "training-run-config/population-bound-excludes-start": populated((p) => (bounds(p).learning_rate_micro = range(1100, 2000))),
    "training-run-config/population-share-bound-excludes-start": populated((p) => (bounds(p).ladder_ppm = range(0, 400000))),
    "training-run-config/population-override-outside-bound": populated((p) => (p.member_ppo = [{ member: 2, epochs: 5 }])),
    "training-run-config/population-target-kl-bound-unset": populated((p) => (bounds(p).target_kl_micro = range(1, 10))),
    "training-run-config/population-member-ppo-unsorted": populated((p) => (p.member_ppo = [{ member: 2, epochs: 3 }, { member: 1, epochs: 3 }])),
    "training-run-config/population-member-ppo-duplicate": populated((p) => (p.member_ppo = [{ member: 1, epochs: 3 }, { member: 1, epochs: 2 }])),
    "training-run-config/population-member-ppo-out-of-range": populated((p) => (p.member_ppo = [{ member: 4, epochs: 3 }])),
    "training-run-config/play-temperature-default": runConfigWith((c) => (runSection(c, "generation").play = { temperature_ppm: 1000000 })),
    "training-run-config/inference-above-parallel": runConfigWith((c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 3 })),
    "training-run-config/inference-search-labels": distilling((c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 2 })),
    "training-run-config/inference-population": populated((_p, c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 2 })),
    "training-run-config/learner-cuda-graphs-cpu": runConfigWith((c) => (runSection(c, "learner").cuda_graphs = true)),
    "training-run-config/learner-cuda-graphs-population": populated((_p, c) => Object.assign(runSection(c, "learner"), { device: "cuda", cuda_graphs: true })),
    "clone-run-config/situation-weights-no-recent-history": weighted({ streak_ppm: 5000000 }, {}),
    "clone-run-config/situation-weights-no-threat-rows": weighted({ streak_ppm: 5000000, threatened_ppm: 2000000 }, { recent_history: true }),
    "clone-run-config/heads-do-not-divide-width": cloneWith((c) => (runSection(c, "model").n_heads = 3)),
    "clone-run-config/picks-exceed-team": cloneWith((c) => {
      const encoder = runSection(runSection(c, "model"), "encoder");
      encoder.max_team = 3;
      encoder.max_picks = 4;
    }),
    // Schema-valid, refused by the LeagueRunRecord reader: the counts agree, and the opponents are sorted and unique.
    "league-run-record/counts-disagree": leagueRunWith((r) => (r.forfeits = 2)),
    "league-run-record/episodes-not-two-per-game": leagueRunWith((r) => (r.episodes = 9)),
    "league-run-record/unsorted-opponents": leagueRunWith((r) => (r.opponents = [...(leagueRun.opponents as unknown[])].reverse())),
    "league-run-record/duplicate-opponent": leagueRunWith((r) => (r.opponents = [{ opponent_policy_id: pairId, games: 3 }, { opponent_policy_id: pairId, games: 3 }])),
    "league-run-record/causes-do-not-sum": leagueRunWith((r) => (r.forfeit_causes = [{ cause: "crash", count: 2 }])),
    "league-run-record/unsorted-causes": leagueRunWith((r) => {
      r.games = 8;
      r.forfeits = 3;
      r.forfeit_causes = [{ cause: "latency_overrun", count: 2 }, { cause: "crash", count: 1 }];
      r.opponents = [{ opponent_policy_id: pairId, games: 6 }, { opponent_policy_id: "random-legal@tiny", games: 2 }];
    }),
    "league-run-record/duplicate-cause": leagueRunWith((r) => {
      r.forfeits = 2;
      r.games = 7;
      r.forfeit_causes = [{ cause: "crash", count: 1 }, { cause: "crash", count: 1 }];
      r.opponents = [{ opponent_policy_id: pairId, games: 5 }, { opponent_policy_id: "random-legal@tiny", games: 2 }];
    }),
    "league-run-record/baselines-unsorted": damageRunWith((r) => (r.baselines = [{ ...damageEntry, policy_id: "random-legal@tiny", games: 2 }, damageEntry])),
    "league-run-record/baseline-duplicate": damageRunWith((r) => (r.baselines = [damageEntry, damageEntry])),
    "league-run-record/baseline-games-disagree": damageEntryWith((e) => (e.games = 2)),
    "league-run-record/baseline-not-an-opponent": damageEntryWith((e) => (e.policy_id = "damage-aware@v2")),
    "league-run-record/baseline-probe-runs-exceed-queries": damageEntryWith((e) => (e.counts = { ...baselineCounts, probe_runs: 411 })),
    "league-run-record/baseline-unsupported-exceed-queries": damageEntryWith((e) => (e.counts = { ...baselineCounts, unsupported_queries: 411 })),
    "league-run-record/baseline-refusals-exceed-queries": damageEntryWith((e) => (e.counts = { ...baselineCounts, probe_refusals: 411 })),
    "league-run-record/baseline-decisions-exceed": damageEntryWith((e) => (e.counts = { ...baselineCounts, preview_decisions: 10 })),
    "league-run-record/opponents-do-not-sum": leagueRunWith((r) => (r.opponents = [{ opponent_policy_id: pairId, games: 4 }, { opponent_policy_id: "random-legal@tiny", games: 1 }])),
    "checkpoint-record/duplicate-training-sets": recordWith((r) => (r.training_set_hashes = [hexOf("5"), hexOf("5")])),
    "checkpoint-record/parent-is-self": recordWith((r) => (r.parent = r.checkpoint_id)),
    "checkpoint-record/opponent-is-self": recordWith((r) => (r.league_opponents = [r.checkpoint_id])),
    "checkpoint-record/exploiter-of-self": recordWith((r) => (r.exploiter_target = r.checkpoint_id)),
    "engine-data/unsorted-species": { ...engineData, species: [speciesB, speciesA] },
    "engine-data/duplicate-species": { ...engineData, species: [speciesA, speciesA] },
    "engine-data-2/unsorted-conditions": mutated(engineData2, (t) => (t.conditions as unknown[]).reverse()),
    "engine-data-2/duplicate-condition": mutated(engineData2, (t) => (t.conditions as unknown[]).splice(1, 0, (t.conditions as unknown[])[0])),
    "engine-data/dangling-type": mutated(engineData, (t) => ((t.species as { types: string[] }[])[0] as { types: string[] }).types = ["nosuchtype"]),
    "engine-data/short-damage-row": mutated(engineData, (t) => ((t.types as { damage_taken: number[] }[])[0] as { damage_taken: number[] }).damage_taken.pop()),
    // Schema-valid, refused by the readers: the hashes must be sorted and unique.
    "evaluation-run-manifest/unsorted": { schema_version: 1, run_id: "eval-run-3", sealed: false, episode_hashes: [hashB, hashA] },
    "evaluation-run-manifest/duplicate": { schema_version: 1, run_id: "eval-run-3", sealed: false, episode_hashes: [hashA, hashA] },
    // Schema-valid, refused by readTrainingSet: a learner_ready set must name its policy.
    "training-set/learner-ready-no-policy": mutated(training.set, (t) => delete t.behaviour_policy_id),
    // Schema-valid, refused by the stream check: choice must be among the candidates.
    "training-example/choice-not-in-candidates": { ...exampleOf("battle"), choice: "not a candidate" },
    // Schema-valid, refused by the worker's and the client's readers: the profile cannot compare fields.
    // ADR-022 section 3: rows sorted and unique; and every damaging move part of every candidate has its row.
    "policy-query/features-unsorted": withFeatures(battleQuery, [rowAt(1), rowAt(0), ...featureRows.slice(2)]),
    "policy-query/features-duplicate-row": withFeatures(battleQuery, [rowAt(0), rowAt(0), ...featureRows.slice(1)]),
    "policy-query/features-missing-row": withFeatures(battleQuery, featureRows.filter((r) => !(r.slot === rowAt(0).slot && r.move === rowAt(0).move && r.mega === rowAt(0).mega))),
    "training-example/features-unsorted": featuresOnExample([rowAt(1), rowAt(0), ...featureRows.slice(2)]),
    // probe-damage/2 (erratum E-22.3.2): the arrays present exactly under /2, each sorted and unique by its key, and covering the request.
    "policy-query/features-2-array-under-1": { ...(withFeatures(battleQuery, featureRows) as Record<string, unknown>), candidate_features: { ...featureSetRef, rows: featureRows, speeds: arrays2.speeds } },
    "policy-query/features-2-missing-array": dropArray(with2(battleQuery), "foe_priorities"),
    "policy-query/features-2-threats-unsorted": with2(battleQuery, { threats: reversed(arrays2.threats) }),
    "policy-query/features-2-speeds-duplicate": with2(battleQuery, { speeds: [arrays2.speeds[0], ...arrays2.speeds] }),
    "policy-query/features-2-priorities-unsorted": with2(battleQuery, { own_priorities: reversed(arrays2.own_priorities) }),
    "policy-query/features-2-foe-priorities-unsorted": with2(battleQuery, { foe_priorities: reversed(arrays2.foe_priorities) }),
    "policy-query/features-2-missing-speed-row": with2(battleQuery, { speeds: arrays2.speeds.slice(1) }),
    "policy-query/features-2-missing-foe-priority": with2(battleQuery, { foe_priorities: arrays2.foe_priorities.slice(1) }),
    "policy-query/features-2-missing-own-priority": with2(battleQuery, { own_priorities: arrays2.own_priorities.slice(1) }),
    "policy-query/features-2-foreign-own": with2(battleQuery, { threats: [...arrays2.threats, { ...(arrays2.threats[0] as Record<string, unknown>), own: 5 }] }),
    "policy-query/features-3-missing-belief-threats": mutated(with3(battleQuery) as Record<string, unknown>, (v) => delete (v.candidate_features as Record<string, unknown>).belief_threats),
    "policy-query/features-3-refused-with-rows": with3(battleQuery, { belief_threats_refused: "evidence_has_no_support" }),
    "policy-query/features-3-refused-under-2": with2(battleQuery, { belief_threats_refused: "evidence_has_no_support" }),
    "policy-query/features-3-belief-under-2": with2(battleQuery, { belief_threats: beliefThreats }),
    "policy-query/features-3-belief-unsorted": with3(battleQuery, { belief_threats: reversed(beliefThreats) }),
    "policy-query/features-3-belief-repeats-revealed": with3(battleQuery, { belief_threats: sortedBelief([...beliefThreats, beliefRow({ move: "thunderbolt", foe: 1 })]) }),
    "policy-query/features-3-belief-foreign-own": with3(battleQuery, { belief_threats: [...beliefThreats, beliefRow({ own: 5 })] }),
    "training-example/features-3-belief-under-2": example2({ belief_threats: beliefThreats }),
    "training-example/features-3-belief-unsorted": example3({ belief_threats: reversed(beliefThreats) }),
    // probe-outcome/1 (erratum E-22.5.3): the arrays present exactly then, outcomes sorted, with its branches and values consistent, covering the request.
    "policy-query/features-outcome-under-2": with2(battleQuery, { outcomes: outcomeRows }),
    "policy-query/features-outcome-missing-array": dropArray(withOutcome(battleQuery) as never, "outcomes" as never),
    "policy-query/features-outcome-missing-speeds": dropArray(withOutcome(battleQuery) as never, "speeds"),
    "policy-query/features-outcome-unsorted": withOutcome(battleQuery, { outcomes: swapped(outcomeRows) }),
    "policy-query/features-outcome-duplicate": withOutcome(battleQuery, { outcomes: [outcomeRows[0], ...outcomeRows] }),
    "policy-query/features-outcome-missing-switch-branch": withOutcome(battleQuery, { outcomes: outcomeRows.slice(1) }),
    "policy-query/features-outcome-missing-move-branch": withOutcome(battleQuery, { outcomes: [outcomeRows[0], ...outcomeRows.slice(3)] }),
    "policy-query/features-outcome-assumed-with-revealed": withOutcome(battleQuery, { outcomes: [outcomeRows[0], outcomeRow(1, { assumed: true }), ...outcomeRows.slice(2)] }),
    "policy-query/features-outcome-switch-with-foe-move": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { foe_move: "protect" }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-success-mismatch": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { success_ppm: 950001 }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-precondition-mismatch": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { precondition: "chance" }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-missing-part": withOutcome(battleQuery, { outcomes: outcomeRows.filter((r) => !firstPart(outcomeRows as Record<string, unknown>[]).includes(r)) }),
    "policy-query/features-outcome-foreign-part": withOutcome(battleQuery, { outcomes: [...outcomeRows, ...(firstPart(outcomeRows as Record<string, unknown>[]).map((r) => ({ ...r, slot: 3 })) as unknown[])] }),
    "policy-query/features-outcome-history-unknown-under-2": with2(battleQuery, { threats: [{ kind: "unsupported", own: 0, mega: false, foe: 1, move: "protect", reason: "history_unknown" }, ...arrays2.threats.slice(1)] }),
    "training-example/features-outcome-under-2": example2({ outcomes: outcomeRows }),
    "training-example/features-outcome-missing-array": mutated(exampleOutcome() as Record<string, unknown>, (v) => delete (v.candidate_features as Record<string, unknown>).outcomes),
    "training-example/features-outcome-unsorted": exampleOutcome({ outcomes: swapped(outcomeRows) }),
    "training-example/features-outcome-missing-switch-branch": exampleOutcome({ outcomes: outcomeRows.slice(1) }),
    "training-example/features-outcome-success-mismatch": exampleOutcome({ outcomes: [outcomeRow(0, { success_ppm: 950001 }), ...outcomeRows.slice(1)] }),
    "training-example/features-outcome-history-unknown-under-2": example2({ rows: [{ kind: "unsupported", slot: (featureRows[0] as { slot: number }).slot, move: (featureRows[0] as { move: number }).move, target: (featureRows[0] as { target: number }).target, mega: false, reason: "history_unknown" }, ...featureRows.slice(1)] }),
    "training-example/features-2-array-under-1": { ...exampleOf("battle"), candidate_features: { ...featureSetRef, rows: featureRows, threats: arrays2.threats } },
    "training-example/features-2-missing-array": dropArray(example2(), "speeds"),
    "training-example/features-2-speeds-unsorted": example2({ speeds: reversed(arrays2.speeds) }),
    "policy-query/identity-differs": mutated(battleQuery, (q) => (q.identity = { ...battleQuery.identity, request_seq: battleQuery.identity.request_seq + 1 })),
    // The default temperature has one encoding: absent.
    "policy-query/temperature-explicit-default": queryOf("battle", { ...sampleBy, temperature_ppm: 1000000 }),
    "policy-query/evaluate-duplicate-candidate": mutated(evalQuery, (q) => ((q.candidates as unknown[])[1] = (evalQuery.candidates as unknown[])[0])),
    // Empty candidates are for a value query alone; a value query is value-only (no candidates, no rows, no sheet).
    "policy-query/no-candidates": { ...battleQuery, candidates: [] },
    "policy-query/value-with-candidates": { ...valueQuery, candidates: battleQuery.candidates },
    "policy-query/value-with-features": { ...valueQuery, candidate_features: { ...featureSetRef, rows: [] } },
    "policy-query/value-with-sheet": { ...valueQuery, opponent_sheet: beliefSheet },
    "policy-query/duplicate-candidate": mutated(battleQuery, (q) => ((q.candidates as unknown[])[1] = (battleQuery.candidates as unknown[])[0])),
    "policy-handshake/unsorted-contracts": helloWith((m) => (m.contracts = contractsOf().reverse())),
    "policy-handshake/duplicate-contracts": helloWith((m) => (m.contracts = [contractsOf()[0], contractsOf()[0]])),
    "policy-handshake/unsorted-checkpoints": readyWith((m) => (m.checkpoints = [...checkpoints].reverse())),
    // Schema-valid, refused by the team readers (ADR-013 section 4): what the profile cannot compute or compare.
    "role-set-table/unsorted-species": roleSetsWith((t) => (t.species = [...roleSets.species].reverse())),
    "role-set-table/duplicate-sets": roleSetsWith((t) => (firstSets(t)[1] = firstSets(t)[0] as Record<string, unknown>)),
    "role-set-table/unsorted-sets": roleSetsWith((t) => firstSets(t).reverse()),
    "role-set-table/unsorted-moves": roleSetsWith((t) => (firstSets(t)[0] = { ...firstSets(t)[0], moves: [...((roleSets.species[0] as { sets: { moves: string[] }[] }).sets[0] as { moves: string[] }).moves].reverse() })),
    "role-set-table/unknown-species": roleSetsWith((t) => ((t.species as { id: string }[])[0] as { id: string }).id = "aaaaaaaaa"),
    "role-set-table/foreign-move": roleSetsWith((t) => (firstSets(t)[1] = { ...firstSets(t)[1], moves: ["zzzzzzzz"] })),
    "role-set-table/foreign-ability": roleSetsWith((t) => (firstSets(t)[1] = { ...firstSets(t)[1], abilities: ["zzzzzzzz"] })),
    "role-set-table/stale-vocabulary-hash": roleSetsWith((t) => (t.vocabulary_hash = hexOf("f"))),
    "move-class-table/unsorted-class": moveClassesWith((t) => ((t.classes as Record<string, string[]>).protection = [...moveClasses.classes.protection].reverse())),
    "move-class-table/duplicate-id": moveClassesWith((t) => ((t.classes as Record<string, string[]>).protection = [moveClasses.classes.protection[0] as string, moveClasses.classes.protection[0] as string])),
    "move-class-table/foreign-move": moveClassesWith((t) => ((t.classes as Record<string, string[]>).protection = [...moveClasses.classes.protection, "zzzzzzzz"])),
    "move-class-table/status-incomplete": moveClassesWith((t) => ((t.classes as Record<string, string[]>).status = moveClasses.classes.status.slice(1))),
    "move-class-table/stale-engine-data-hash": moveClassesWith((t) => (t.engine_data_hash = hexOf("f"))),
    "team-vocabulary/unsorted-roster": vocabularyWith((v) => (v.roster = [...vocabulary.roster].reverse())),
    "team-vocabulary/duplicate-moves": vocabularyWith((v) => ((v.roster as { moves: string[] }[])[0] as { moves: string[] }).moves = [(vocabulary.roster[0] as { moves: string[] }).moves[0] as string, (vocabulary.roster[0] as { moves: string[] }).moves[0] as string]),
    "team-vocabulary/unsorted-natures": vocabularyWith((v) => (v.natures = [...vocabulary.natures].reverse())),
    "team-vocabulary/unsorted-items": vocabularyWith((v) => (v.items = [...vocabulary.items].reverse())),
    "team-vocabulary/picked-over-max": vocabularyWith((v) => (v.rules = { ...vocabulary.rules, picked_team_size: vocabulary.rules.max_team_size + 1 })),
    "team-vocabulary/min-over-max": vocabularyWith((v) => (v.rules = { ...vocabulary.rules, min_team_size: vocabulary.rules.max_team_size + 1 })),
    "team-vocabulary/stale-engine-data-hash": vocabularyWith((v) => (v.engine_data_hash = hexOf("f"))),
    "team-vocabulary/unknown-species": vocabularyWith((v) => ((v.roster as { id: string }[])[0] as { id: string }).id = "aaaaaaaaa"),
    "team-vocabulary/foreign-ability": vocabularyWith((v) => ((v.roster as { abilities: string[] }[])[0] as { abilities: string[] }).abilities = [(vocabularyTable.abilities.find((a) => !(vocabularyTable.species[0] as { abilities: string[] }).abilities.includes(a.id)) as { id: string }).id]),
    "team-record/team-hash-mismatch": recordWithTeam((r) => (r.team_hash = hexOf("a"))),
    "team-record/canonical-hash-mismatch": recordWithTeam((r) => (r.canonical_team_hash = hexOf("a"))),
    "team-record/paste-not-engine-export": recordWithTeam((r) => (r.paste = `${teamRecord.paste}\n\n`)),
    "team-record/paste-unreproduced-line": recordWithTeam((r) => (r.paste = `${teamRecord.paste}\nSPs: 1 HP`)),
    "team-record/duplicate-label-ids": recordWithTeam((r) => (r.labels = [teamRecord.labels[0], teamRecord.labels[0], teamRecord.labels[2]])),
    "team-record/labels-out-of-order": recordWithTeam((r) => (r.labels = [teamRecord.labels[1], teamRecord.labels[0], teamRecord.labels[2]])),
    "team-record/value-not-in-label": recordWithTeam((r) => (r.labels = [{ label_id: "speed_control", value: "sideways" }, teamRecord.labels[1], teamRecord.labels[2]])),
    "team-record/foreign-label-set": recordWithTeam((r) => (r.label_set_hash = hexOf("a"))),
    "team-label-set/duplicate-label-ids": mutated(labelSet, (l) => (l.labels = [labelSet.labels[0], labelSet.labels[0]])),
    "team-label-set/duplicate-values": mutated(labelSet, (l) => ((l.labels as { values: unknown[] }[])[0] as { values: unknown[] }).values = [(labelSet.labels[0] as { values: unknown[] }).values[0], (labelSet.labels[0] as { values: unknown[] }).values[0]]),
    "team-label-set/default-is-a-value": mutated(labelSet, (l) => ((l.labels as { default: string }[])[1] as { default: string }).default = "yes"),
    "team-label-set/unsorted-ids": mutated(labelSet, (l) => ((l.labels as { values: { when: { moves: string[] } }[] }[])[0] as { values: { when: { moves: string[] } }[] }).values = [{ value: "both", when: { kind: "has_move", moves: ["trickroom", "tailwind"] } } as never]),
    "team-label-set/unknown-engine-id": mutated(labelSet, (l) => ((l.labels as { values: { when: { moves: string[] } }[] }[])[0] as { values: { when: { moves: string[] } }[] }).values = [{ value: "ghost", when: { kind: "has_move", moves: ["nosuchmove"] } } as never]),
    "team-generator-config/unsorted-item-weights": configWith((c) => (c.item_weights = [...generatorConfig.item_weights].reverse())),
    "team-generator-config/duplicate-item-weights": configWith((c) => (c.item_weights = [generatorConfig.item_weights[0], generatorConfig.item_weights[0]])),
    "team-generator-config/shares-not-1000": configWith((c) => (c.proposal = mixture([mixtureRoleSets, { ...mixtureUniform, share_permille: 200 }]))),
    "team-generator-config/components-unsorted": configWith((c) => (c.proposal = mixture([mixtureUniform, mixtureRoleSets]))),
    "team-generator-config/duplicate-kind": configWith((c) => (c.proposal = mixture([{ ...mixtureUniform, share_permille: 500 }, { ...mixtureUniform, share_permille: 500 }]))),
    "team-generator-config/unknown-item": configWith((c) => (c.item_weights = [{ item: "nosuchitem", weight: 1 }])),
    "team-dataset-manifest/evaluation-only-near-over-draws": datasetWith((d) => (d.evaluation_only = { d_team: 6, near_references: 10 ** 9 })),
    "team-dataset-manifest/splits-out-of-order": datasetWith((d) => (d.splits = [...datasetManifest.splits].reverse())),
    "team-dataset-manifest/stratum-not-lowest-member": datasetWith((d) => (d.merged_cells = [{ stratum: 7, cells: [8, 9] }])),
    "team-dataset-manifest/split-cell-is-a-member": datasetWith((d) => (d.merged_cells = [{ stratum: 0, cells: [0, 7] }])),
    "team-dataset-manifest/merged-stratum-missing": datasetWith((d) => (d.merged_cells = [{ stratum: 3, cells: [3, 5] }])),
    "team-dataset-manifest/teams-not-quota-sum": datasetWith((d) => (d.splits = [{ ...datasetManifest.splits[0], teams: 6 }, datasetManifest.splits[1]])),
    "team-dataset-manifest/unsorted-cells": datasetWith((d) => (d.splits = [{ ...datasetManifest.splits[0], cells: [...(datasetManifest.splits[0] as { cells: unknown[] }).cells].reverse() }, datasetManifest.splits[1]])),
    "team-snapshot-manifest/unsorted-dataset-hashes": snapshotWith((s) => (s.dataset_hashes = [hexOf("b"), hexOf("a")])),
    "team-snapshot-manifest/wrong-logical-hash": snapshotWith((s) => (s.logical_snapshot_hash = hexOf("a"))),
    "team-snapshot-manifest/object-path-differs": snapshotWith((s) => ((s.shards as { object_key: string }[])[0] as { object_key: string }).object_key = `pub/v1/shards/${hexOf("a")}`),
    "team-snapshot-manifest/ranges-do-not-tile": snapshotWith((s) => (((s.shards as { cell_ranges: { first_row: number }[] }[])[0] as { cell_ranges: { first_row: number }[] }).cell_ranges[1] as { first_row: number }).first_row = 4),
    "team-snapshot-manifest/ranges-out-of-order": snapshotWith((s) => ((s.shards as { cell_ranges: unknown[] }[])[0] as { cell_ranges: unknown[] }).cell_ranges = [{ stratum: 7, first_row: 0, rows: 2 }, { stratum: 0, first_row: 2, rows: 3 }]),
    "team-snapshot-manifest/rows-not-range-sum": snapshotWith((s) => ((s.shards as { rows: number }[])[0] as { rows: number }).rows = 6),
    "team-snapshot-manifest/cells-not-shard-sum": snapshotWith((s) => (s.cells = [{ split: "dev", stratum: 0, rows: 4 }, { split: "dev", stratum: 7, rows: 2 }])),
    "team-snapshot-manifest/cells-missing": snapshotWith((s) => (s.cells = [{ split: "dev", stratum: 0, rows: 3 }])),
    "team-snapshot-manifest/cells-out-of-order": snapshotWith((s) => (s.cells = [{ split: "dev", stratum: 7, rows: 2 }, { split: "dev", stratum: 0, rows: 3 }])),
    "team-snapshot-manifest/shards-out-of-order": mutated(extendedSnapshot, (s) => (s.shards = [...(extendedSnapshot.shards as unknown[])].reverse())),
    "team-snapshot-manifest/duplicate-shard": mutated(snapshot, (s) => (s.shards = [snapshotBase.shards[0], { ...snapshotBase.shards[0], split: "validation" }])),
    // ADR-026 erratum E2: schema-valid, refused by the readers (a label's candidate rules; a label manifest's sums and order).
    "training-example/search-target-prior-short": targetOf((t) => t.prior_ppm.pop()),
    "training-example/search-target-unsorted": targetOf((t) => (t.entries = [{ candidate: 3, q_ppm: 480000 }, { candidate: 0, q_ppm: 620000 }])),
    "training-example/search-target-duplicate": targetOf((t) => (t.entries = [{ candidate: 3, q_ppm: 480000 }, { candidate: 3, q_ppm: 490000 }])),
    "training-example/search-target-out-of-range": targetOf((t) => (t.entries = [{ candidate: 0, q_ppm: 620000 }, { candidate: battleCandidates, q_ppm: 480000 }])),
    "training-example/search-target-pending": mutated(targetOf(() => {}), (e) => (((e.candidates as Record<string, unknown>[])[3] as Record<string, unknown>).pending = true)),
    "training-example/search-target-no-candidates": mutated(targetOf(() => {}), (e) => delete e.candidates),
    "training-example/search-target-prior-zero": targetOf((t) => (t.prior_ppm = t.prior_ppm.map(() => 0))),
    "training-set/search-labels-unsorted": labelsSet((l) => (l.refused = [{ reason: "below_min_valid", count: 2 }, { reason: "belief_refused", count: 1 }])),
    "training-set/search-labels-duplicate-reason": labelsSet((l) => (l.refused = [{ reason: "belief_refused", count: 1 }, { reason: "belief_refused", count: 2 }])),
    "training-set/search-labels-count-mismatch": labelsSet((l) => (l.labelled = training.set.examples + 1)),
    // Schema-valid, refused by readTrainingSet and the Python stream check (the profile has no if/then): the routed id of ADR-032 section 4.
    "training-set/routed-equals-primary": { ...training.set, routed_behaviour_policy_id: training.set.behaviour_policy_id },
    "training-set/routed-without-learner-ready": mutated(training.set, (t) => {
      delete t.learner_ready;
      t.routed_behaviour_policy_id = `policy:${hexOf("7")}`;
    }),
    "training-set/unsorted-episodes": { ...training.set, episode_hashes: [hashB, hashA] },
    "training-set/duplicate-manifests": { ...training.set, evaluation_manifest_hashes: [hashA, hashA] },
    "episode/sparring-synthetic": collected({ kind: "sparring", session_id: "sparring-session-1" }),
    // The rule named on an Episode whose lists it does not change.
    "episode/candidate-rule-unneeded": ruled(episode, CANDIDATE_RULE),
    "episode/class-below-opponent": collected({ ...league, opponent_team_data_class: "private" }),
    // A private run's league Episode (ADR-015 erratum E1, #1062) whose opponent's team is private, kept synthetic-labelled: the
    // class may rise above its teams (a floor) but never fall below them. The private loader's tests flip the label in code.
    "episode/class-below-floor": collected({ ...league, run_id: "private-run-1", opponent_team_data_class: "private" }),
    // The floor a private run's Episode carries (ADR-015 erratum E1 item 5), with the label flipped to synthetic: both teams are
    // synthetic, so only the stored floor makes the Episode refusable.
    "episode/class-below-stored-floor": collected({ ...league, ...classed, run_id: "private-run-1", class_floor: "private" }),
  };
  const invalid: Record<string, unknown> = {
    "opponent-sheet/extra-slot-field": sheetWith((slot) => (slot.real_item = "ix")),
    "opponent-sheet/float-ppm": sheetWith((slot) => (slot.brought_ppm = 666666.5)),
    "opponent-sheet/zero-entry-ppm": sheetWith((slot) => (field(slot, "item").entries = [{ id: "ix", ppm: 0 }])),
    "opponent-sheet/no-slots": mutated(beliefSheet, (b) => (b.slots = [])),
    "opponent-sheet/unknown-source-kind": mutated(beliefSheet, (b) => ((b.source as Record<string, unknown>).kind = "sampled-world")),
    "opponent-sheet/unknown-refusal": mutated(sheetOf("belief", unknownSlot, { refusal: "format_mismatch" }), () => undefined),
    "opponent-sheet/too-many-entries": sheetWith((slot) => (field(slot, "ability").entries = "abcdefghi".split("").map((id) => ({ id: `a${id}`, ppm: 1 })))),
    "opponent-sheet/null-item-field": sheetWith((slot) => (slot.item = null)),
    "policy-query/opponent-sheet-null": { ...battleQuery, opponent_sheet: null },
    "training-example/opponent-sheet-oracle-kind": { ...exampleOf("battle"), opponent_sheet: sheetOf("oracle-diagnostic", exactSlot) },
    "checkpoint-record/no-manifest": recordWith((r) => delete r.manifest),
    "checkpoint-record/own-model-check-no-battle": checkedWith({ battles: 0 }),
    "checkpoint-record/simulators-empty": recordWith((r) => (r.simulators = [])),
    "checkpoint-record/simulators-unknown-tier": recordWith((r) => (r.simulators = [{ ...nativeSimulators[0], tier: "partial" }])),
    "checkpoint-record/simulators-unknown-routing-format": recordWith((r) => (r.simulators = [{ ...nativeSimulators[0], routing_format: 3 }])),
    "checkpoint-record/simulators-wrong-kind": recordWith((r) => (r.simulators = [{ ...nativeSimulators[0], kind: "jax" }])),
    "training-run-config/native-backend-probe-tier": nativeBackendsWith([nativeBattle, { ...nativeProbe, tier: "full" }]),
    "training-run-config/native-backend-unknown-kind": nativeBackendsWith([nativeBattle, { ...nativeProbe, kind: "damage-kernel" }]),
    "training-run-config/native-backend-three": nativeBackendsWith([nativeBattle, nativeProbe, nativeProbe]),
    "training-run-config/native-backend-unknown-tier": nativeBackendWith({ ...nativeBackend, tier: "gold" }, true),
    "training-run-config/native-backend-no-tier": nativeBackendWith({ kind: "battle-native", backend_format: 1, backend_commit: "3b5315bc".padEnd(40, "0"), admission_hash: hexOf("a") }, true),
    "training-run-config/native-backend-unknown-routing-format": nativeBackendWith({ ...nativeBackend, routing_format: 3 }, true),
    "training-run-config/experiment-arm-false": nativeBackendWith(nativeBackend, false),
    "training-run-config/sheet-regimes-share-over": sheetRegimesWith((c) => ((c.sheet_regimes as Record<string, unknown>).closed_share_ppm = 1000001)),
    "training-run-config/sheet-regimes-unknown-source": sheetRegimesWith((c) => ((c.sheet_regimes as Record<string, unknown>).closed_sheet_source = "oracle")),
    "league-run-record/native-extra-field": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, other: 0 })),
    "league-run-record/native-missing-count": mutated(nativeLeagueRun, (r) => delete (r.native as Record<string, unknown>).divergences),
    "league-run-record/native-fractional-count": mutated(nativeLeagueRun, (r) => (r.native = { ...nativeCounts, native_games: 4.5 })),
    "league-run-record/regimes-extra-field": mutated(sheetLeagueRun, (r) => (r.regimes = { open: 2, closed: 4, other: 0 })),
    "checkpoint-record/game-manifests-empty": recordWith((r) => (r.game_manifests = [])),
    "checkpoint-record/short-checkpoint-id": recordWith((r) => (r.checkpoint_id = "abc")),
    "checkpoint-record/uppercase-parent": recordWith((r) => (r.parent = hexOf("A"))),
    "checkpoint-record/unknown-role": recordWith((r) => (r.role = "value")),
    "checkpoint-record/public-class": recordWith((r) => (r.data_class = "public")),
    "checkpoint-record/blank-lineage": recordWith((r) => (r.lineage_id = "")),
    "checkpoint-record/no-learner-state": recordWith((r) => delete r.learner_state_hash),
    "run-metrics/extra-field": runMetricsWith((r) => (r.notes = "x")),
    "run-metrics/tensor-audit-extra-field": runMetricsWith((r) => (r.tensor_audit = { mode: "full", checked: 1, mismatched: 0, ms: 1, share: 1 })),
    "run-metrics/sheet-cost-without-a-total": runMetricsWith((r) => (r.sheet_cost = { blocks: 1, play_ms: 1, writer_ms: 1, load_ms: 1, episodes: 1, rebuilt_episodes: 0 })),
    "run-metrics/sheet-blocks-scenarios-half": runMetricsWith((r) => (r.sheet_blocks = { decisions: 1, recomputed: 1, ms: 1, scenarios: { skipped: 1 } })),
    "run-metrics/sheet-blocks-extra-field": runMetricsWith((r) => (r.sheet_blocks = { decisions: 1, recomputed: 1, ms: 1, share: 1 })),
    "run-metrics/tensor-audit-unknown-mode": runMetricsWith((r) => (r.tensor_audit = { mode: "some", checked: 1, mismatched: 0, ms: 1 })),
    "run-metrics/inference-divergence-extra-field": runMetricsWith((r) => (r.inference_divergence = { max_batch: 2, decisions: 2, sampled: 1, differing: 0, max_prior_diff_ppm: 0, target_met: true, share: 1 })),
    "run-metrics/inference-device-extra-field": runMetricsWith((r) => (r.inference_device = { device: "cuda", workers: 1, device_batches: 1, cpu_batches: 0, allocation_fallbacks: 0, forced: false, seconds: 1 })),
    "run-metrics/inference-divergence-fractional": runMetricsWith((r) => (r.inference_divergence = { max_batch: 2, decisions: 2, sampled: 1, differing: 0, max_prior_diff_ppm: 0.5, target_met: true })),
    "run-metrics/fractional-ms": runMetricsWith((r) => (r.phase_ms = { ...runMetrics.phase_ms, play: 1.5 })),
    "run-metrics/negative-reserved": runMetricsWith((r) => (r.peak_accelerator_reserved_bytes = -1)),
    "run-metrics/device-memory-extra-field": runMetricsWith((r) => (r.device_memory_at_end = { in_use: 1, total: 2, free: 1 })),
    "run-metrics/learner-passes-unknown-store": runMetricsWith((r) => {
      r.learner_passes = { battle: { store: "maybe", passes: 1, candidates: 1, padded_candidates: 1, width_median: 1, width_max: 1, mean_median: 1, mean_max: 1 } };
    }),
    "run-metrics/learner-shared-parts-false": runMetricsWith((r) => ((r as { learner_shared_parts?: boolean }).learner_shared_parts = false)),
    "run-metrics/early-load-no-reasons": runMetricsWith((r) => (r.early_load = { episodes: 2, used: 1, held_bytes: 1, limit_bytes: 1, workers: 1, cpu_ms: 1 })),
    "run-metrics/profile-unknown-field": runMetricsWith((r) => (r.profile = { ...profileSample(), kernel: 1 })),
    "run-metrics/profile-fractional-ms": runMetricsWith((r) => {
      const profile = profileSample();
      (profile.game_processes as Record<string, unknown>).e_sim_ms = 1.5;
      r.profile = profile;
    }),
    "run-metrics/profile-no-workers": runMetricsWith((r) => {
      const { policy_workers: _workers, ...rest } = profileSample();
      r.profile = rest;
    }),
    "run-metrics/unknown-rss-field": runMetricsWith((r) => (r.peak_rss_bytes = { driver: 1, kernel: 2 })),
    "run-metrics/fractional-rss": runMetricsWith((r) => (r.peak_rss_bytes = { driver: 1.5 })),
    "run-metrics/negative-memory": runMetricsWith((r) => (r.peak_accelerator_memory_bytes = -1)),
    "run-metrics/missing-phase": runMetricsWith((r) => (r.phase_ms = { play: 1, write: 1, load: 1, train: 1 })),
    "run-metrics/unknown-device": runMetricsWith((r) => (r.device = "tpu")),
    "run-metrics/zero-threads": runMetricsWith((r) => (r.threads = 0)),
    "run-metrics/short-config-hash": runMetricsWith((r) => (r.run_config_hash = "abc")),
    "run-metrics/no-counts": runMetricsWith((r) => delete r.counts),
    "league-run-record/unknown-forfeit-cause": leagueRunWith((r) => (r.forfeit_causes = [{ cause: "timeout", count: 1 }])),
    "league-run-record/empty-forfeit-causes": leagueRunWith((r) => (r.forfeit_causes = [])),
    "league-run-record/zero-cause-count": leagueRunWith((r) => (r.forfeit_causes = [{ cause: "crash", count: 0 }])),
    "league-run-record/extra-field": leagueRunWith((r) => (r.notes = "x")),
    "league-run-record/fractional-games": leagueRunWith((r) => (r.games = 6.5)),
    "league-run-record/zero-generation": leagueRunWith((r) => (r.generation = 0)),
    "league-run-record/next-derivation": leagueRunWith((r) => (r.seed_derivation = "league-seed/2")),
    "league-run-record/short-config-hash": leagueRunWith((r) => (r.run_config_hash = "abc")),
    "league-run-record/bare-pair-id": leagueRunWith((r) => (r.pair_policy_id = "a".repeat(64))),
    "league-run-record/no-plan-hash": leagueRunWith((r) => delete r.plan_hash),
    "clone-run-config/unknown-model-option": cloneWith((c) => (runSection(c, "model").options = { wide: 1 })),
    "clone-run-config/unknown-encoder-option": cloneWith((c) => (runSection(runSection(c, "model"), "encoder").options = { wide: 1 })),
    "clone-run-config/candidate-matchup-false": cloneWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { candidate_matchup: false }),
    ),
    "clone-run-config/factored-preview-false": cloneWith(
      (c) => (runSection(c, "model").options = { factored_preview: false }),
    ),
    "clone-run-config/shared-trunk-false": cloneWith(
      (c) => (runSection(c, "model").options = { shared_trunk: false }),
    ),
    "clone-run-config/separate-value-unknown": cloneWith(
      (c) => (runSection(c, "model").options = { separate_value: "shared" }),
    ),
    "clone-run-config/policy-output-scale-default": cloneWith(
      (c) => (runSection(c, "model").options = { policy_output_scale_ppm: 1000000 }),
    ),
    "clone-run-config/candidate-target-false": cloneWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { candidate_target: false }),
    ),
    "clone-run-config/recent-history-false": cloneWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { recent_history: false }),
    ),
    "clone-run-config/exact-volatiles-false": cloneWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { exact_volatiles: false }),
    ),
    "clone-run-config/history-facts-false": cloneWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { history_facts: false }),
    ),
    "clone-run-config/candidate-features-unknown-set": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/9", feature_set_hash: hexOf("c") } };
    }),
    "clone-run-config/situation-weights-float": weighted({ streak_ppm: 5000000.5 }, { recent_history: true }),
    "clone-run-config/situation-weights-zero": weighted({ streak_ppm: 0 }, { recent_history: true }),
    "clone-run-config/situation-weights-over-cap": weighted({ streak_ppm: 100000001 }, { recent_history: true }),
    "clone-run-config/situation-weights-extra-field": weighted({ streak_ppm: 5000000, other_ppm: 1 }, { recent_history: true }),
    "clone-run-config/situation-weights-threatened-alone": weighted({ threatened_ppm: 2000000 }, { recent_history: true, candidate_features: outcomeFeatures }),
    "clone-run-config/extra-field": cloneWith((c) => (c.notes = "x")),
    "clone-run-config/fractional-rate": cloneWith((c) => (runSection(c, "clone").learning_rate_micro = 0.5)),
    "clone-run-config/zero-epochs": cloneWith((c) => (runSection(c, "clone").epochs = 0)),
    "clone-run-config/holdout-over-half": cloneWith((c) => (runSection(c, "clone").holdout = { key: "d".repeat(64), ppm: 500001 })),
    "clone-run-config/holdout-short-digest": cloneWith((c) => (runSection(c, "clone").holdout = { key: "d", ppm: 1 })),
    "clone-run-config/learned-teacher": cloneWith((c) => (runSection(c, "teacher").behaviour_policy_id = `policy:${"a".repeat(64)}`)),
    "clone-run-config/short-set-hash": cloneWith((c) => (runSection(c, "teacher").training_set_hash = "abc")),
    "clone-run-config/no-teacher": cloneWith((c) => delete c.teacher),
    "clone-run-config/unknown-device": cloneWith((c) => (runSection(c, "learner").device = "tpu")),
    "clone-run-config/next-version": cloneWith((c) => (c.schema_version = 2)),
    "training-run-config/extra-field": runConfigWith((c) => (c.notes = "x")),
    "training-run-config/play-temperature-zero": runConfigWith((c) => (runSection(c, "generation").play = { temperature_ppm: 0 })),
    "training-run-config/play-temperature-fractional": runConfigWith((c) => (runSection(c, "generation").play = { temperature_ppm: 0.5 })),
    "training-run-config/play-extra-field": runConfigWith((c) => (runSection(c, "generation").play = { temperature_ppm: 500000, truncation: 1 })),
    "training-run-config/play-empty": runConfigWith((c) => (runSection(c, "generation").play = {})),
    "training-run-config/fractional-rate": runConfigWith((c) => (runSection(c, "ppo").learning_rate_micro = 0.5)),
    "training-run-config/zero-target-kl": runConfigWith((c) => (runSection(c, "ppo").target_kl_micro = 0)),
    "training-run-config/schedule-zero-generations": runConfigWith(
      (c) => (runSection(c, "ppo").learning_rate_schedule = { kind: "linear", final_micro: 100, generations: 0 }),
    ),
    "training-run-config/entropy-zero-generations": runConfigWith(
      (c) => (runSection(c, "ppo").entropy_schedule = { kind: "linear", final_micro: 0, generations: 0 }),
    ),
    "training-run-config/preview-bootstrap-above-one": runConfigWith((c) => (runSection(c, "ppo").preview_bootstrap_micro = 1000001)),
    "training-run-config/preview-bootstrap-fractional": runConfigWith((c) => (runSection(c, "ppo").preview_bootstrap_micro = 0.5)),
    "training-run-config/potential-zero": runConfigWith((c) => (runSection(c, "ppo").shaping = { coef_micro: 0 })),
    "training-run-config/potential-fractional": runConfigWith((c) => (runSection(c, "ppo").shaping = { coef_micro: 0.5 })),
    "training-run-config/potential-extra-field": runConfigWith((c) => (runSection(c, "ppo").shaping = { coef_micro: 1000000, schedule: { kind: "constant" } })),
    "training-run-config/entropy-unknown-kind": runConfigWith((c) => (runSection(c, "ppo").entropy_schedule = { kind: "cosine" })),
    "training-run-config/schedule-unknown-kind": runConfigWith((c) => (runSection(c, "ppo").learning_rate_schedule = { kind: "cosine" })),
    "training-run-config/unknown-model-option": runConfigWith((c) => (runSection(c, "model").options = { wide: 1 })),
    "training-run-config/unknown-encoder-option": runConfigWith((c) => (runSection(runSection(c, "model"), "encoder").options = { wide: 1 })),
    "training-run-config/candidate-matchup-false": runConfigWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { candidate_matchup: false }),
    ),
    "training-run-config/factored-preview-false": runConfigWith(
      (c) => (runSection(c, "model").options = { factored_preview: false }),
    ),
    "training-run-config/uniform-kl-zero": runConfigWith((c) => {
      runSection(c, "ppo").uniform_kl = { coef_micro: 0, schedule: { kind: "constant" } };
    }),
    "training-run-config/uniform-kl-above-cap": runConfigWith((c) => {
      runSection(c, "ppo").uniform_kl = { coef_micro: 1000001, schedule: { kind: "constant" } };
    }),
    "training-run-config/uniform-kl-float": runConfigWith((c) => {
      runSection(c, "ppo").uniform_kl = { coef_micro: 10000.5, schedule: { kind: "constant" } };
    }),
    "training-run-config/uniform-kl-no-schedule": runConfigWith((c) => {
      runSection(c, "ppo").uniform_kl = { coef_micro: 10000 };
    }),
    "training-run-config/uniform-kl-extra-field": runConfigWith((c) => {
      runSection(c, "ppo").uniform_kl = { coef_micro: 10000, schedule: { kind: "constant" }, support: "all" };
    }),
    "training-run-config/mirrored-passes-unknown": runConfigWith((c) => (runSection(c, "ppo").mirrored_passes = { old_probability: "new" })),
    "training-run-config/mirrored-passes-empty": runConfigWith((c) => (runSection(c, "ppo").mirrored_passes = {})),
    "training-run-config/aux-moves-zero": runConfigWith((c) => {
      runSection(c, "model").options = { aux_move_head: true };
      runSection(c, "ppo").aux_moves = { coef_micro: 0 };
    }),
    "training-run-config/aux-moves-extra-field": runConfigWith((c) => {
      runSection(c, "model").options = { aux_move_head: true };
      runSection(c, "ppo").aux_moves = { coef_micro: 50000, schedule: { kind: "constant" } };
    }),
    "training-run-config/aux-move-head-false": runConfigWith(
      (c) => (runSection(c, "model").options = { aux_move_head: false }),
    ),
    "training-run-config/aux-opponent-zero": runConfigWith((c) => {
      runSection(c, "model").options = { aux_opponent_heads: true };
      runSection(c, "ppo").aux_opponent = { action_micro: 0 };
    }),
    "training-run-config/aux-opponent-extra-field": runConfigWith((c) => {
      runSection(c, "model").options = { aux_opponent_heads: true };
      runSection(c, "ppo").aux_opponent = { action_micro: 50000, target_micro: 1 };
    }),
    "training-run-config/aux-opponent-heads-false": runConfigWith(
      (c) => (runSection(c, "model").options = { aux_opponent_heads: false }),
    ),
    "clone-run-config/aux-opponent-heads-false": cloneWith(
      (c) => (runSection(c, "model").options = { aux_opponent_heads: false }),
    ),
    "clone-run-config/aux-move-head-false": cloneWith(
      (c) => (runSection(c, "model").options = { aux_move_head: false }),
    ),
    "training-run-config/shared-trunk-false": runConfigWith(
      (c) => (runSection(c, "model").options = { shared_trunk: false }),
    ),
    "training-run-config/separate-value-unknown": runConfigWith(
      (c) => (runSection(c, "model").options = { separate_value: "shared" }),
    ),
    "training-run-config/policy-output-scale-default": runConfigWith(
      (c) => (runSection(c, "model").options = { policy_output_scale_ppm: 1000000 }),
    ),
    "training-run-config/candidate-target-false": runConfigWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { candidate_target: false }),
    ),
    "training-run-config/recent-history-false": runConfigWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { recent_history: false }),
    ),
    "training-run-config/exact-volatiles-false": runConfigWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { exact_volatiles: false }),
    ),
    "training-run-config/history-facts-false": runConfigWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { history_facts: false }),
    ),
    "training-run-config/candidate-features-true": runConfigWith(
      (c) => (runSection(runSection(c, "model"), "encoder").options = { candidate_features: true }),
    ),
    "training-run-config/candidate-features-short-hash": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: "abc" } };
    }),
    "training-run-config/candidate-features-unknown-set": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { candidate_features: { feature_set: "probe-damage/9", feature_set_hash: hexOf("c") } };
    }),
    "training-run-config/zero-games": runConfigWith((c) => (runSection(c, "generation").games = 0)),
    "training-run-config/unknown-device": runConfigWith((c) => (runSection(c, "learner").device = "tpu")),
    "training-run-config/no-ppo": runConfigWith((c) => delete c.ppo),
    "training-run-config/blank-run-name": runConfigWith((c) => (runSection(c, "seeds").run_key = "")),
    "training-run-config/unknown-baseline": runConfigWith((c) => {
      ((runSection(c, "generation").baseline_games as Record<string, unknown>[])[0] as Record<string, unknown>).actor = "heuristic";
    }),
    "league-run-record/baseline-no-identity": damageRunWith((r) => (r.baselines = [{ policy_id: damageId, games: 3, counts: baselineCounts }])),
    "league-run-record/baseline-extra-count": damageEntryWith((e) => (e.counts = { ...baselineCounts, wall_clock_ms: 5 })),
    "league-run-record/baseline-fractional-count": damageEntryWith((e) => (e.counts = { ...baselineCounts, queries: 410.5 })),
    "league-run-record/empty-baselines": damageRunWith((r) => (r.baselines = [])),
    "training-run-config/four-baselines": runConfigWith((c) => {
      runSection(c, "generation").baseline_games = ["a", "b", "c", "d"].map((n) => ({ actor: "actor-rule", policy_id: `actor-rule@${n}`, games: 1 }));
    }),
    "training-run-config/dataset-short-hash": runConfigWith((c) => (c.team_dataset = { path: ".tmp/datasets/train-v1", dataset_hash: "abc" })),
    "training-run-config/public-teams-no-share": withPublicTeams((p) => delete p.share_permille),
    "training-run-config/public-teams-share-zero": withPublicTeams((p) => (p.share_permille = 0)),
    "training-run-config/public-teams-weight-zero": withPublicTeams((p) => (p.source_weights = [{ source_id: "league-a", weight: 0 }])),
    "training-run-config/dataset-no-path": runConfigWith((c) => (c.team_dataset = { dataset_hash: hexOf("5") })),
    "training-run-config/population-members-zero": populated((p) => (p.members = 0)),
    "training-run-config/population-members-seventeen": populated((p) => (p.members = 17)),
    "training-run-config/population-three-exploiters": populated((p) => (p.exploiters = 3)),
    "training-run-config/population-extra-field": populated((p) => (p.snapshots = 1)),
    "training-run-config/population-missing-shares": populated((p) => delete p.shares),
    "training-run-config/population-fractional-share": populated((p) => (p.shares = { ladder_ppm: 500000.5, self_play_ppm: 250000, past_pool_ppm: 249999.5 })),
    "training-run-config/population-bound-missing-max": populated((p) => (bounds(p).epochs = { min: 1 })),
    "training-run-config/population-override-no-member": populated((p) => (p.member_ppo = [{ epochs: 3 }])),
    "training-run-config/start-from-generation-zero": startingFrom((start) => (start.generation = 0)),
    "training-run-config/start-from-unknown-optimiser": startingFrom((start) => (start.optimiser = "restored")),
    "training-run-config/start-from-no-ancestry": startingFrom((start) => delete start.ancestry_hash),
    "training-run-config/start-from-extra-field": startingFrom((start) => (start.path = "runs/earlier")),
    "training-run-config/warm-start-short-id": runConfigWith((c) => (c.warm_start = { preview: "abc", battle: hexOf("b") })),
    "training-run-config/warm-start-upper-case": runConfigWith((c) => (c.warm_start = { preview: "A".repeat(64), battle: hexOf("b") })),
    "training-run-config/warm-start-missing-battle": runConfigWith((c) => (c.warm_start = { preview: hexOf("a") })),
    "training-run-config/warm-start-extra-field": runConfigWith((c) => (c.warm_start = { preview: hexOf("a"), battle: hexOf("b"), anchor: hexOf("c") })),
    "training-run-config/search-distill-zero-share": distilling((c) => (runSection(c, "generation").search_labels = { search_config_hash: hexOf("d"), label_share_ppm: 0, start_generation: 3 })),
    "training-run-config/search-distill-zero-aggregate": distilling((c) => (runSection(c, "ppo").search_distill = { coef_micro: 1000000, c_scale_micro: 4000000, min_spread_ppm: 20000, aggregate_generations: 0 })),
    "training-run-config/search-distill-extra-field": distilling((c) => (runSection(c, "ppo").search_distill = { coef_micro: 1000000, c_scale_micro: 4000000, min_spread_ppm: 20000, aggregate_generations: 4, anneal: 1 })),
    "training-run-config/search-distill-short-hash": distilling((c) => (runSection(c, "generation").search_labels = { search_config_hash: "abc", label_share_ppm: 40000, start_generation: 3 })),
    "training-run-config/value-warmup-zero": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").value_warmup = { generations: 0 };
    }),
    "training-run-config/value-warmup-extra-field": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").value_warmup = { generations: 2, epochs: 1 };
    }),
    "training-run-config/value-warmup-fractional": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").value_warmup = { generations: 1.5 };
    }),
    "training-run-config/anchor-negative-kl": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").anchor = { kl_micro: -1, schedule: { kind: "constant" } };
    }),
    "training-run-config/imitation-zero-share": runConfigWith((c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(c, "ppo").imitation = { training_set_hash: hexOf("e"), coef_micro: 100000, share_ppm: 0, schedule: { kind: "constant" } };
    }),
    "training-run-config/imitation-short-hash": runConfigWith((c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(c, "ppo").imitation = { training_set_hash: "abc", coef_micro: 100000, share_ppm: 250000, schedule: { kind: "constant" } };
    }),
    "training-run-config/imitation-extra-field": runConfigWith((c) => {
      c.warm_start = { battle: hexOf("b") };
      runSection(c, "ppo").imitation = { training_set_hash: hexOf("e"), coef_micro: 100000, share_ppm: 250000, schedule: { kind: "constant" }, anneal: 1 };
    }),
    "training-run-config/anchor-threatened-zero-kl": threatening((a) => (a.threatened = { kl_micro: 0, schedule: { kind: "constant" } })),
    "training-run-config/anchor-threatened-no-schedule": threatening((a) => (a.threatened = { kl_micro: 1000000 })),
    "training-run-config/anchor-threatened-extra-field": threatening((a) => (a.threatened = { kl_micro: 1000000, schedule: { kind: "constant" }, role: "battle" })),
    "training-run-config/anchor-no-schedule": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").anchor = { kl_micro: 100000 };
    }),
    "training-run-config/anchor-linear-zero-generations": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").anchor = { kl_micro: 100000, schedule: { kind: "linear", final_micro: 0, generations: 0 } };
    }),
    "training-run-config/anchor-extra-field": runConfigWith((c) => {
      c.warm_start = { preview: hexOf("a"), battle: hexOf("b") };
      runSection(c, "ppo").anchor = { kl_micro: 100000, schedule: { kind: "constant" }, target: "preview" };
    }),
    "training-run-config/next-version": runConfigWith((c) => (c.schema_version = 2)),
    "checkpoint-record/extra-field": recordWith((r) => (r.verdicts = [])),
    "checkpoint-record/bad-encoder-version": recordWith((r) => (r.encoder_version = "stub-1")),
    "checkpoint-record/next-version": recordWith((r) => (r.schema_version = 2)),
    "engine-data/damage-code-4": mutated(engineData, (t) => ((t.types as { damage_taken: number[] }[])[0] as { damage_taken: number[] }).damage_taken[0] = 4),
    "engine-data/three-types": mutated(engineData, (t) => ((t.species as { types: string[] }[])[0] as { types: string[] }).types = ["bug", "dark", "fire"]),
    "engine-data/unknown-category": mutated(engineData, (t) => ((t.moves as { category: string }[])[0] as { category: string }).category = "Typeless"),
    "engine-data/extra-field": { ...engineData, learnsets: [] },
    "engine-data/next-version": { ...engineData, schema_version: 2 },
    "engine-data-2/no-conditions": mutated(engineData2, (t) => delete t.conditions),
    "engine-data-2/extra-field": { ...engineData2, learnsets: [] },
    "engine-data-2/version-1": { ...engineData2, schema_version: 1 },
    "engine-data-2/condition-without-name": mutated(engineData2, (t) => delete ((t.conditions as Record<string, unknown>[])[0] as Record<string, unknown>).name),
    "engine-data/short-commit": { ...engineData, showdown_commit: "7244fe8" },
    "move-class-table/missing-class": moveClassesWith((t) => delete (t.classes as Record<string, unknown>).protection),
    "move-class-table/extra-class": moveClassesWith((t) => ((t.classes as Record<string, unknown>).switches = [])),
    "move-class-table/extra-field": moveClassesWith((t) => (t.learnsets = [])),
    "move-class-table/next-version": moveClassesWith((t) => (t.schema_version = 2)),
    "move-class-table/short-commit": moveClassesWith((t) => (t.showdown_commit = "7244fe8")),
    "move-class-table/bad-move-id": moveClassesWith((t) => ((t.classes as Record<string, string[]>).protection = ["Protect"])),
    "role-set-table/no-species": roleSetsWith((t) => delete t.species),
    "role-set-table/empty-sets": roleSetsWith((t) => ((t.species as { sets: unknown[] }[])[0] as { sets: unknown[] }).sets = []),
    "role-set-table/empty-moves": roleSetsWith((t) => (firstSets(t)[0] = { ...firstSets(t)[0], moves: [] })),
    "role-set-table/bad-role": roleSetsWith((t) => (firstSets(t)[0] = { ...firstSets(t)[0], role: "Support|Lead" })),
    "role-set-table/level-field": roleSetsWith((t) => ((t.species as Record<string, unknown>[])[0] as Record<string, unknown>).level = 50),
    "role-set-table/extra-field": roleSetsWith((t) => (t.learnsets = [])),
    "role-set-table/next-version": roleSetsWith((t) => (t.schema_version = 2)),
    "role-set-table/short-commit": roleSetsWith((t) => (t.showdown_commit = "7244fe8")),
    "role-set-table/bad-source-path": roleSetsWith((t) => (t.source_path = "../private-data/sets.json")),
    "team-vocabulary/no-rules": vocabularyWith((v) => delete v.rules),
    "team-vocabulary/short-commit": vocabularyWith((v) => (v.showdown_commit = "7244fe8")),
    "team-vocabulary/extra-field": vocabularyWith((v) => (v.learnsets = [])),
    "team-vocabulary/next-version": vocabularyWith((v) => (v.schema_version = 2)),
    "team-vocabulary/bad-stat": vocabularyWith((v) => (v.natures = [{ ...vocabulary.natures[0], plus: "hp" }])),
    "team-vocabulary/empty-pool": vocabularyWith((v) => (v.roster = [{ ...vocabulary.roster[0], moves: [] }])),
    "team-vocabulary/zero-item-clause": vocabularyWith((v) => (v.rules = { ...vocabulary.rules, item_clause: 0 })),
    "team-record/no-paste": recordWithTeam((r) => delete r.paste),
    "team-record/uppercase-team-hash": recordWithTeam((r) => (r.team_hash = hexOf("A"))),
    "team-record/extra-field": recordWithTeam((r) => (r.rating = 1500)),
    "team-record/next-version": recordWithTeam((r) => (r.schema_version = 2)),
    "team-record/sealed-split": recordWithTeam((r) => (r.origin = { ...teamRecord.origin, split: "sealed" })),
    "team-record/negative-index": recordWithTeam((r) => (r.origin = { ...teamRecord.origin, index: -1 })),
    "team-record/float-draw-counter": recordWithTeam((r) => (r.origin = { ...teamRecord.origin, draw_counter: 1.5 })),
    "team-record/label-extra-field": recordWithTeam((r) => (r.labels = [{ ...teamRecord.labels[0], weight: 1 }])),
    "team-record/empty-paste": recordWithTeam((r) => (r.paste = "")),
    "team-label-set/no-labels": mutated(labelSet, (l) => (l.labels = [])),
    "team-label-set/unknown-predicate": mutated(labelSet, (l) => ((l.labels as { values: unknown[] }[])[0] as { values: unknown[] }).values = [{ value: "x", when: { kind: "has_type", types: ["fire"] } }]),
    "team-label-set/nested-all-of": mutated(labelSet, (l) => ((l.labels as { values: unknown[] }[])[0] as { values: unknown[] }).values = [{ value: "x", when: { kind: "all_of", of: [{ kind: "all_of", of: [] }] } }]),
    "team-label-set/empty-ids": mutated(labelSet, (l) => ((l.labels as { values: unknown[] }[])[0] as { values: unknown[] }).values = [{ value: "x", when: { kind: "has_move", moves: [] } }]),
    "team-label-set/extra-field": mutated(labelSet, (l) => (l.scores = [])),
    "team-generator-config/usage-component": configWith((c) => (c.proposal = mixture([{ kind: "usage", share_permille: 500 }, mixtureUniform]))),
    "team-generator-config/usage-without-floor": configWith((c) => (c.proposal = mixture([mixtureUniform, { kind: "usage", share_permille: 700, usage_table_hash: hexOf("c"), species_root: 2, set_root: 1 }]))),
    "team-generator-config/usage-floor-over-1000": configWith((c) => (c.proposal = mixture([mixtureUniform, { ...mixtureUsage, share_permille: 700, floor_permille: 1001 }]))),
    "team-generator-config/float-share": configWith((c) => (c.proposal = mixture([mixtureRoleSets, { ...mixtureUniform, share_permille: 300.5 }]))),
    "team-generator-config/gates-float": configWith((c) => (c.proposal = { ...mixture(), gates: gates({ p3_min_bits: 40.5 }) })),
    "team-generator-config/gates-zero-threshold": configWith((c) => (c.proposal = { ...mixture(), gates: gates({ p2_min_accept_permille: 0 }) })),
    "team-dataset-manifest/evaluation-only-no-count": datasetWith((d) => (d.evaluation_only = { d_team: 6 })),
    "team-generator-config/float-weight": configWith((c) => (c.default_item_weight = 0.5)),
    "team-generator-config/iv-over-31": configWith((c) => (c.iv = 32)),
    "team-generator-config/pilot-below-40000": configWith((c) => (c.pilot_draws = 39_999)),
    "team-generator-config/quantile-as-fraction": configWith((c) => (c.fill_quantile_permille = 0.99)),
    "team-generator-config/unknown-policy": configWith((c) => (c.gender_policy = "male")),
    "team-generator-config/no-d-max": configWith((c) => delete c.d_max),
    "team-dataset-manifest/no-splits": datasetWith((d) => (d.splits = [])),
    "team-dataset-manifest/sealed-split": datasetWith((d) => (d.splits = [{ ...datasetManifest.splits[0], split: "sealed" }])),
    "team-dataset-manifest/negative-quota": datasetWith((d) => (d.splits = [{ ...datasetManifest.splits[0], cells: [{ stratum: 0, pilot_hits: 1, quota: -1 }] }])),
    "team-dataset-manifest/short-stream-hex": datasetWith((d) => (d.key = { ...datasetManifest.key, generation_key: "abc" })),
    "team-dataset-manifest/merged-single-cell": datasetWith((d) => (d.merged_cells = [{ stratum: 7, cells: [7] }])),
    "team-dataset-manifest/extra-field": datasetWith((d) => (d.notes = "x")),
    "team-dataset-manifest/no-rejection-log": datasetWith((d) => delete d.rejection_log),
    "team-snapshot-manifest/no-shards": snapshotWith((s) => (s.shards = [])),
    "team-snapshot-manifest/bad-object-path": snapshotWith((s) => ((s.shards as { object_key: string }[])[0] as { object_key: string }).object_key = "shards/x"),
    "team-snapshot-manifest/writer-no-version": snapshotWith((s) => (s.writer = { name: "duckdb", binary_sha256: hexOf("7") })),
    "team-snapshot-manifest/empty-range": snapshotWith((s) => (((s.shards as { cell_ranges: { rows: number }[] }[])[0] as { cell_ranges: { rows: number }[] }).cell_ranges[0] as { rows: number }).rows = 0),
    "team-snapshot-manifest/short-dataset-hash": snapshotWith((s) => (s.dataset_hashes = ["abc"])),
    "team-snapshot-manifest/next-version": snapshotWith((s) => (s.schema_version = 2)),
    "team-snapshot-manifest/extra-field": snapshotWith((s) => (s.uploaded_by = "x")),
    "training-example/provenance": { ...exampleOf("battle"), provenance: { seed: record.seed } },
    "training-example/no-episode-hash": mutated(exampleOf("battle"), (e) => delete e.episode_hash),
    "training-example/omniscient-observation": mutated(exampleOf("battle"), (e) => {
      (e.observation as Record<string, unknown>).omniscient_log = ["|split|p2"];
    }),
    "training-example/short-episode-hash": { ...exampleOf("battle"), episode_hash: "abc" },
    "training-example/empty-candidates": { ...exampleOf("battle"), candidates: [] },
    "training-example/too-many-candidates": { ...exampleOf("battle"), candidates: candidatesOf(1025) },
    "training-example/candidate-no-pending": mutated(exampleOf("battle"), (e) => delete (e.candidates as Record<string, unknown>[])[0]?.pending),
    "training-example/candidate-verdict": mutated(exampleOf("battle"), (e) => ((e.candidates as Record<string, unknown>[])[0] as Record<string, unknown>).legal = true),
    "training-example/search-target-one-entry": targetOf((t) => (t.entries = [{ candidate: 0, q_ppm: 620000 }])),
    "training-example/search-target-too-many": targetOf((t) => (t.entries = Array.from({ length: 17 }, (_, i) => ({ candidate: i, q_ppm: 500000 })))),
    "training-example/search-target-q-over": targetOf((t) => ((t.entries[0] as { q_ppm: number }).q_ppm = 1000001)),
    "training-example/search-target-float": targetOf((t) => ((t.entries[0] as { q_ppm: number }).q_ppm = 0.5)),
    "training-example/search-target-extra-field": targetOf((t) => Object.assign(t, { seed: 1 })),
    "training-set/search-labels-no-hash": labelsSet((l) => delete l.search_identity_hash),
    "training-set/search-labels-zero-count": labelsSet((l) => (l.refused = [{ reason: "belief_refused", count: 0 }])),
    "training-example/unknown-outcome": { ...exampleOf("battle"), outcome: "draw" },
    "training-set/learner-ready-false": { ...training.set, learner_ready: false },
    "training-set/empty-routed-id": { ...training.set, routed_behaviour_policy_id: "" },
    "training-set/empty-policy-id": { ...training.set, behaviour_policy_id: "" },
    "training-set/no-stream-hash": mutated(training.set, (t) => delete t.stream_sha256),
    "training-set/no-examples": { ...training.set, examples: 0 },
    "training-set/public-class": { ...training.set, data_class: "public" },
    "evaluation-run-manifest/no-run-id": { schema_version: 1, sealed: true, episode_hashes: [] },
    "evaluation-run-manifest/uppercase-hash": { ...sealedManifest, episode_hashes: [hashA.toUpperCase()] },
    "evaluation-run-manifest/sealed-flag-string": { ...sealedManifest, sealed: "yes" },
    "policy-query/features-extra-row-field": withFeatures(battleQuery, [{ ...rowAt(0), crit_ppm: 1 }, ...featureRows.slice(1)]),
    "policy-query/features-float": withFeatures(battleQuery, [{ ...rowAt(0), mean_ppm: 150000.5 }, ...featureRows.slice(1)]),
    "policy-query/features-unknown-kind": withFeatures(battleQuery, [{ ...rowAt(0), kind: "estimated" }, ...featureRows.slice(1)]),
    "policy-query/features-unknown-reason": withFeatures(battleQuery, [rowAt(0), { ...rowAt(1), reason: "guess" }, ...featureRows.slice(2)]),
    "policy-query/features-null": { ...battleQuery, candidate_features: null },
    "policy-query/features-no-rows": { ...battleQuery, candidate_features: featureSetRef },
    // probe-damage/2: the arrays are closed and integer-only, their enums closed.
    "policy-query/features-3-refused-unknown-code": with3(battleQuery, { belief_threats: [], belief_threats_refused: "no_idea" }),
    "policy-query/features-3-belief-float": with3(battleQuery, { belief_threats: [beliefRow({ kind: "computed", mean_ppm: 60000.5, max_ppm: 1, min_ppm: 1, ohko_rolls: 0 }), ...beliefThreats.slice(1)] }),
    "policy-query/features-3-belief-no-inclusion": with3(battleQuery, { belief_threats: [Object.fromEntries(Object.entries(beliefRow({})).filter(([key]) => key !== "inclusion_ppm")), ...beliefThreats.slice(1)] }),
    "policy-query/features-3-belief-zero-inclusion": with3(battleQuery, { belief_threats: [beliefRow({ inclusion_ppm: 0 }), ...beliefThreats.slice(1)] }),
    "policy-query/features-3-belief-limit-reason": with3(battleQuery, { belief_threats: [beliefRow({ kind: "unsupported", reason: "unqueueable" }), ...beliefThreats.slice(1)] }),
    // probe-outcome/1: the outcomes are closed and integer-only, their enums closed.
    "policy-query/features-outcome-unknown-precondition": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { precondition: "maybe" }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-unknown-reason": withOutcome(battleQuery, { outcomes: [unsupportedOutcome(0, "guess"), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-unknown-action": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { action: "pass" }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-float": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { hit_ppm: 950000.5 }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-ppm-out-of-range": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { success_ppm: 1000001 }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-extra-field": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { crit_ppm: 1 }), ...outcomeRows.slice(1)] }),
    "policy-query/features-outcome-bad-foe-move": withOutcome(battleQuery, { outcomes: [outcomeRow(1, { foe_move: "Thunder Bolt" }), ...outcomeRows.slice(2)] }),
    "policy-query/features-outcome-computed-with-reason": withOutcome(battleQuery, { outcomes: [outcomeRow(0, { reason: "query_kind" }), ...outcomeRows.slice(1)] }),
    "training-example/features-outcome-float": exampleOutcome({ outcomes: [outcomeRow(0, { precondition_ppm: 1000000.5 }), ...outcomeRows.slice(1)] }),
    "policy-query/features-2-unknown-relation": with2(battleQuery, { speeds: [{ ...(arrays2.speeds[0] as Record<string, unknown>), kind: "computed", relation: "faster" }, ...arrays2.speeds.slice(1)] }),
    "policy-query/features-2-float": with2(battleQuery, { threats: [{ ...(arrays2.threats[0] as Record<string, unknown>), kind: "computed", mean_ppm: 90000.5, max_ppm: 1, min_ppm: 1, ohko_rolls: 0 }, ...arrays2.threats.slice(1)] }),
    "policy-query/features-2-unknown-reason": with2(battleQuery, { own_priorities: [{ kind: "unsupported", slot: 0, move: 1, mega: false, reason: "guess" }, ...arrays2.own_priorities.slice(1)] }),
    "policy-query/features-2-threat-limit-reason": with2(battleQuery, { threats: [{ kind: "unsupported", own: 0, mega: false, foe: 1, move: "thunderbolt", reason: "unqueueable" }, ...arrays2.threats.slice(1)] }),
    "policy-query/features-2-priority-out-of-range": with2(battleQuery, { foe_priorities: [{ kind: "computed", foe: 1, move: "protect", priority: 10000 }, ...arrays2.foe_priorities.slice(1)] }),
    "policy-query/features-2-extra-array-field": with2(battleQuery, { speeds: [{ ...(arrays2.speeds[0] as Record<string, unknown>), crit_ppm: 1 }, ...arrays2.speeds.slice(1)] }),
    "policy-query/features-2-bad-move-id": with2(battleQuery, { foe_priorities: [{ kind: "computed", foe: 1, move: "Thunder Bolt", priority: 0 }, ...arrays2.foe_priorities.slice(1)] }),
    "training-example/features-2-float": example2({ own_priorities: [{ kind: "computed", slot: 0, move: 1, mega: false, priority: 0.5 }, ...arrays2.own_priorities.slice(1)] }),
    "training-example/features-float": featuresOnExample([{ ...rowAt(0), max_ppm: 1.5 }, ...featureRows.slice(1)]),
    "policy-handshake/ready-short-sheet-hash": readyWith((m) => (m.opponent_sheet = { ...sheetSetRef, feature_set_hash: "abc" })),
    "training-run-config/opponent-sheet-true": runConfigWith((c) => (runSection(runSection(c, "model"), "encoder").options = { opponent_sheet: true })),
    "training-run-config/opponent-sheet-unknown-set": runConfigWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { opponent_sheet: { ...sheetSetRef, feature_set: "opponent-sheet/2" } };
    }),
    "clone-run-config/opponent-sheet-short-hash": cloneWith((c) => {
      runSection(runSection(c, "model"), "encoder").options = { opponent_sheet: { ...sheetSetRef, feature_set_hash: "abc" } };
    }),
    "policy-handshake/ready-short-feature-hash": readyWith((m) => (m.feature_set = { ...featureSetRef, feature_set_hash: "abc" })),
    "policy-query/value-with-u": queryOf("battle", { kind: "value", u: 1 }),
    "evaluation-reply/value-float": valueOf(0.5),
    "evaluation-reply/value-no-identity": mutated(valueOf(0), (r) => delete ((r.reply as Record<string, Record<string, unknown>>).value as Record<string, unknown>).identity),
    "policy-handshake/ready-value-query-false": readyWith((m) => (m.value_query = false)),
    "policy-handshake/hello-inference-one": helloWith((m) => (m.inference = { kind: "batched", max_batch: 1 })),
    "policy-handshake/ready-inference-unknown-kind": readyWith((m) => (m.inference = { kind: "streamed", max_batch: 2 })),
    "policy-handshake/ready-inference-unknown-device": readyWith((m) => (m.inference = { kind: "batched", max_batch: 2, device: "rocm" })),
    "training-run-config/inference-max-batch-one": runConfigWith((c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 1 })),
    "training-run-config/inference-unknown-kind": runConfigWith((c) => (runSection(c, "generation").inference = { kind: "async", max_batch: 2 })),
    "training-run-config/inference-extra-field": runConfigWith((c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 2, threads: 2 })),
    "training-run-config/inference-device-cpu": runConfigWith((c) => (runSection(c, "generation").inference = { kind: "batched", max_batch: 2, device: "cpu" })),
    "policy-query/too-many-candidates": { ...battleQuery, candidates: candidatesOf(1025) },
    "policy-query/seed": { ...battleQuery, seed: record.seed },
    "policy-query/candidate-verdict": mutated(battleQuery, (q) => ((q.candidates as Record<string, unknown>[])[0] as Record<string, unknown>).legal = true),
    "policy-query/unknown-sampling": { ...battleQuery, sampling: { kind: "temperature", t: 2 } },
    "policy-query/temperature-zero": queryOf("battle", { ...sampleBy, temperature_ppm: 0 }),
    "policy-query/temperature-above-default": queryOf("battle", { ...sampleBy, temperature_ppm: 1000001 }),
    "policy-query/temperature-float": queryOf("battle", { ...sampleBy, temperature_ppm: 500000.5 }),
    "policy-query/argmax-with-temperature": queryOf("battle", { kind: "argmax", temperature_ppm: 500000 }),
    "policy-query/argmax-with-truncation": queryOf("battle", { kind: "argmax", truncation: { kind: "threshold", min_ppm: 30000 } }),
    "policy-query/truncation-unknown-kind": queryOf("battle", { ...sampleBy, truncation: { kind: "top_p", min_ppm: 30000 } }),
    "policy-query/threshold-zero": queryOf("battle", { ...sampleBy, truncation: { kind: "threshold", min_ppm: 0 } }),
    "policy-query/threshold-one": queryOf("battle", { ...sampleBy, truncation: { kind: "threshold", min_ppm: 1000000 } }),
    "policy-query/u-negative": { ...battleQuery, sampling: { kind: "sample", u: -1 } },
    "policy-query/argmax-with-u": { ...battleQuery, sampling: { kind: "argmax", u: 1 } },
    "policy-query/no-policy-id": mutated(battleQuery, (q) => delete q.policy_id),
    "policy-query/no-query-id": mutated(battleQuery, (q) => delete q.query_id),
    "policy-query/omniscient-observation": mutated(battleQuery, (q) => ((q.observation as Record<string, unknown>).omniscient_log = ["|split|p2"])),
    // The evaluate kind takes no u, no temperature and no truncation; a reply carries integers in the contract's ranges only.
    "policy-query/evaluate-with-u": { ...battleQuery, sampling: { kind: "evaluate", u: 1 } },
    "policy-query/evaluate-with-temperature": { ...battleQuery, sampling: { kind: "evaluate", temperature_ppm: 500000 } },
    // A pick is a draw (u, and optionally a temperature and a truncation) and nothing else; the reply's choice is a non-empty string.
    "policy-query/evaluate-pick-no-u": { ...battleQuery, sampling: { kind: "evaluate", pick: { temperature_ppm: 500000 } } },
    "policy-query/evaluate-pick-with-kind": { ...battleQuery, sampling: { kind: "evaluate", pick: { kind: "sample", u: 1 } } },
    "policy-query/evaluate-pick-u-negative": { ...battleQuery, sampling: { kind: "evaluate", pick: { u: -1 } } },
    "policy-query/evaluate-pick-temperature-zero": { ...battleQuery, sampling: { kind: "evaluate", pick: { u: 1, temperature_ppm: 0 } } },
    "policy-query/evaluate-pick-temperature-float": { ...battleQuery, sampling: { kind: "evaluate", pick: { u: 1, temperature_ppm: 0.5 } } },
    "evaluation-reply/choice-empty": withChoice(evaluationOf(priorOf(battleQuery.candidates.length), 620000), ""),
    "evaluation-reply/choice-number": withChoice(evaluationOf(priorOf(battleQuery.candidates.length), 620000), 1),
    "evaluation-reply/float-value": evaluationOf([1000000], 0.5),
    "evaluation-reply/prior-above-one": evaluationOf([1000001], 0),
    "evaluation-reply/no-value": mutated(evaluationOf([1000000], 0), (r) => delete ((r.reply as Record<string, Record<string, unknown>>).evaluation as Record<string, unknown>).value_ppm),
    "evaluation-reply/empty-prior": evaluationOf([], 0),
    "evaluation-reply/recommendation": replyOf({ kind: "recommendation", recommendation }),
    "evaluation-reply/extra-field": { ...evaluationOf([1000000], 0), probabilities: [1] },
    "policy-reply/unknown-error": replyOf({ kind: "error", error: "timeout", detail: "slow" }),
    "policy-reply/unknown-cause": replyOf({ kind: "error", error: "invalid_query", detail: "the encoder has no place for what the game has shown", cause: "slow" }),
    "evaluation-reply/unknown-cause": replyOf({ kind: "error", error: "invalid_query", detail: "the encoder has no place for what the game has shown", cause: "slow" }),
    "policy-reply/unknown-kind": replyOf({ kind: "retry" }),
    "policy-reply/extra-field": { ...replyOf({ kind: "recommendation", recommendation }), probabilities: [1] },
    "policy-reply/no-query-id": mutated(replyOf({ kind: "recommendation", recommendation }), (r) => delete r.query_id),
    "policy-reply/bad-outcome": replyOf({ kind: "recommendation", recommendation: { ...recommendation, deadline_outcome: "late" } }),
    "policy-handshake/hello-with-encoder": helloWith((m) => (m.encoder_version = "stub-1")),
    "policy-handshake/unknown-contract": helloWith((m) => (m.contracts = [{ ...contractsOf()[0], name: "Episode" }])),
    "policy-handshake/short-schema-hash": helloWith((m) => (m.contracts = [{ ...contractsOf()[0], schema_sha256: "abc" }])),
    "policy-handshake/ready-no-checkpoints": readyWith((m) => delete m.checkpoints),
    "policy-handshake/unknown-kind": helloWith((m) => (m.kind = "bye")),
    "request-identity/rqid-zero": { ...identity, rqid: 0 },
    "legal-choice-set/next-version": mutated(legal, (s) => (s.schema_version = 2)),
    "decision-context/negative-budget": { ...context, policy_budget_ms: -1 },
    "engine-request/z-move-offer": mutated(turn.request, (r) => {
      ((r.active as unknown[])[0] as Record<string, unknown>).canZMove = [];
    }),
    "player-channel-log/public-class": {
      schema_version: 1,
      data_class: "public",
      player: "p1",
      lines: record.channels.p1,
    },
    "private-team-spec/extra-set-field": mutated(team, (s) => {
      ((s.team as unknown[])[0] as Record<string, unknown>).secret = "x";
    }),
    "version-manifest/short-commit": { ...record.manifest, showdown_commit: "7244fe8" },
    "preview-observation/omniscient-log": { ...previewObservation, omniscient_log: ["|split|p2"] },
    "battle-observation/opponent-team": { ...battleObservation, opponent_team: team },
    "recommendation/unknown-outcome": {
      schema_version: 1,
      identity,
      choice: "move 1 1, move 1 2",
      source_policy_id: "first-legal@golden",
      elapsed_ms: 3,
      deadline_outcome: "late",
    },
    "episode/candidate-rule-unknown": ruled(waitingEpisode, "own-waiting-switches/2"),
    "episode/omniscient-log": { ...episode, omniscient_log: [] },
    "episode/collection-no-run-id": collected({ ...classed, kind: "league", seed: record.seed, opponent_policy_id: "first-legal@golden" }),
    "episode/collection-league-sealed": collected({ ...league, ...classed, sealed: false }),
    "episode/collection-evaluation-no-seed": collected({ ...classed, kind: "evaluation", run_id: "eval-run-1", sealed: true }),
    "episode/collection-bad-seed": collected({ ...league, ...classed, seed: "1,2,3,4" }),
    "episode/collection-no-opponent-class": collected(league),
    "episode/collection-bad-opponent-class": collected({ ...league, opponent_team_data_class: "public" }),
    "episode/collection-floor-synthetic": collected({ ...league, ...classed, class_floor: "synthetic" }),
    "episode/collection-unknown-kind": collected({ ...classed, kind: "training", run_id: "league-run-1" }),
    "episode/collection-sparring-run-id": collected({ kind: "sparring", session_id: "s", run_id: "r" }),
  };

  const samples: Record<string, unknown> = {};
  const evalSamples = evaluationSamples();
  const progressOnes = await progressSamples(engine);
  const privateOnes = privateSamples(engine);
  const mechanicsOnes = mechanicsSamples(engine);
  const damageAwareOnes = damageAwareSamples();
  const usagePriorOnes = usagePriorSamples(vocabulary as never);
  const usageWeightOnes = usageWeightTableSamples(vocabulary as never);
  const worldWritersOnes = worldWritersSamples(engine, SAMPLE_FORMAT);
  const encoderRebindOnes = encoderRebindSamples();
  const datasetRebindOnes = datasetRebindSamples();
  const featureSetRebindOnes = featureSetRebindSamples();
  const admissionOnes = backendAdmissionSamples();
  const eventOnes = backendEventSamples();
  const checkResultOnes = nativeCheckResultSamples();
  const battleStateOnes = battleStateSpecSamples(engine, SAMPLE_FORMAT);
  const battleTraceOnes = battleTraceSamples();
  const searchConfigOnes = searchConfigSamples(SAMPLE_FORMAT);
  const previewSolveOnes = previewSolveConfigSamples(SAMPLE_FORMAT);
  const privateManifests = privateSnapshotSamples({ manifest: record.manifest, vocabularyHash: teamVocabularyHash(vocabulary as never), labelSetHash });
  const privateTests = privateTestSamples();
  const leagueV2Ones = leagueRunV2Samples({ population: await runConfigHash(populated((p) => { p.members = 2; p.exploiters = 1; }) as unknown as TrainingRunConfig), single: await runConfigHash(populated((p) => { p.members = 1; p.shares = { ladder_ppm: 0, self_play_ppm: 750000, past_pool_ppm: 250000 }; (p.selection as Record<string, unknown>).min_roots = 1; bounds(p).ladder_ppm = range(0, 0); bounds(p).self_play_ppm = range(700000, 800000); }) as unknown as TrainingRunConfig) }, baselineCounts);
  const scriptedOnes = scriptedH2HSamples();
  const throughputOnes = throughputSamples();
  const bestOnes = bestResponseSamples();
  const ladderOnes = ladderRecordSamples();
  const runInputOnes = runInputManifestSamples();
  const runArchiveOnes = runArchiveIndexSamples();
  const shareOrderOnes = shareOrderSamples();
  const shareFailureOnes = shareFailureSamples();
  const shareManifestOnes = shareManifestSamples();
  const runWatchOnes = runWatchRecordSamples();
  const runClaimOnes = runClaimSamples();
  const runCampaignOnes = runCampaignFilesSamples();
  for (const kind of ["valid", "invalid", "readerInvalid"] as const) Object.assign(privateOnes[kind], privateManifests[kind], privateTests[kind]);
  for (const [kind, cases] of [["valid", { ...valid, ...evalSamples.valid, ...progressOnes.valid, ...mechanicsOnes.valid, ...damageAwareOnes.valid, ...usagePriorOnes.valid, ...usageWeightOnes.valid, ...worldWritersOnes.valid, ...encoderRebindOnes.valid, ...datasetRebindOnes.valid, ...featureSetRebindOnes.valid, ...admissionOnes.valid, ...eventOnes.valid, ...checkResultOnes.valid, ...runCampaignOnes.valid, ...battleStateOnes.valid, ...battleTraceOnes.valid, ...searchConfigOnes.valid, ...previewSolveOnes.valid, ...scriptedOnes.valid, ...throughputOnes.valid, ...bestOnes.valid, ...leagueV2Ones.valid, ...ladderOnes.valid, ...runInputOnes.valid, ...runWatchOnes.valid, ...shareFailureOnes.valid, ...runClaimOnes.valid, ...runArchiveOnes.valid, ...shareOrderOnes.valid, ...shareManifestOnes.valid, ...privateOnes.valid }], ["invalid", { ...invalid, ...evalSamples.invalid, ...progressOnes.invalid, ...mechanicsOnes.invalid, ...damageAwareOnes.invalid, ...usagePriorOnes.invalid, ...usageWeightOnes.invalid, ...worldWritersOnes.invalid, ...encoderRebindOnes.invalid, ...datasetRebindOnes.invalid, ...featureSetRebindOnes.invalid, ...admissionOnes.invalid, ...eventOnes.invalid, ...checkResultOnes.invalid, ...runCampaignOnes.invalid, ...battleStateOnes.invalid, ...battleTraceOnes.invalid, ...searchConfigOnes.invalid, ...previewSolveOnes.invalid, ...scriptedOnes.invalid, ...throughputOnes.invalid, ...bestOnes.invalid, ...leagueV2Ones.invalid, ...ladderOnes.invalid, ...runInputOnes.invalid, ...runWatchOnes.invalid, ...shareFailureOnes.invalid, ...runClaimOnes.invalid, ...runArchiveOnes.invalid, ...shareOrderOnes.invalid, ...shareManifestOnes.invalid, ...privateOnes.invalid }], ["reader-invalid", { ...readerInvalid, ...evalSamples.readerInvalid, ...progressOnes.readerInvalid, ...mechanicsOnes.readerInvalid, ...damageAwareOnes.readerInvalid, ...usagePriorOnes.readerInvalid, ...usageWeightOnes.readerInvalid, ...worldWritersOnes.readerInvalid, ...encoderRebindOnes.readerInvalid, ...datasetRebindOnes.readerInvalid, ...featureSetRebindOnes.readerInvalid, ...admissionOnes.readerInvalid, ...eventOnes.readerInvalid, ...checkResultOnes.readerInvalid, ...runCampaignOnes.readerInvalid, ...battleStateOnes.readerInvalid, ...battleTraceOnes.readerInvalid, ...searchConfigOnes.readerInvalid, ...previewSolveOnes.readerInvalid, ...scriptedOnes.readerInvalid, ...throughputOnes.readerInvalid, ...bestOnes.readerInvalid, ...leagueV2Ones.readerInvalid, ...ladderOnes.readerInvalid, ...runInputOnes.readerInvalid, ...runWatchOnes.readerInvalid, ...runClaimOnes.readerInvalid, ...runArchiveOnes.readerInvalid, ...shareOrderOnes.readerInvalid, ...shareManifestOnes.readerInvalid, ...privateOnes.readerInvalid }]] as const) {
    for (const [key, value] of Object.entries(cases)) {
      const [contract, name] = key.split("/") as [string, string];
      samples[`v1/${contract}/${kind}/${name}.json`] = value;
    }
  }
  // Sorted by path (code units), so the committed file's key order never depends on the order the samples are built in (#1298).
  const hashes: Record<string, string> = {};
  for (const path of Object.keys(samples).sort()) {
    hashes[path] = createHash("sha256").update(jcs(samples[path] as Json)).digest("hex");
  }
  samples[SAMPLE_HASHES] = hashes;
  return samples;
}
