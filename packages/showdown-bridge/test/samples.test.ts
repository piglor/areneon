import { PreviewSolveConfigError, readPreviewSolveConfig } from "../src/preview-solve-config.ts";
import { readSearchConfig, SearchConfigError } from "../src/search-config.ts";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { ajvFor } from "@areneon/schema/ajv";
import { beforeAll, describe, expect, it } from "vitest";
import { SAMPLE_FORMAT, sampleSyntheticFixtureHashes } from "../src/sample-inputs.ts";
import { EngineDataError, readEngineData, readEngineDataV2 } from "../src/engine-data.ts";
import { contractVersions, EpisodeError, readTeamDatasetManifest, readTeamGeneratorConfig, readTeamLabelSet, readTeamRecord, readTeamSnapshotManifest, readTeamVocabulary, readRoleSetTable, RoleSetError, readMoveClassTable, MoveClassError, TeamRecordError, TeamVocabularyError, PolicyProtocolError, readEvaluationReply, readHandshake, readPolicyQuery, readPolicyReply, readEpisode, readTrainingRunConfig, readCloneRunConfig, CloneRunConfigError, readLeagueRunRecord, readLeagueRunRecordV2, LeagueRunRecordError, TrainingRunConfigError, readEvaluationRunManifest, readTrainingExample, readTrainingSet, TrainingLoaderError } from "../src/index.ts";
import { EvaluationConfigError, readEvaluationParameters, readEntry, RegisterError, readEvaluationPlan, readSealedSetCommitment, readTrainingGateRule, readEvaluationConfig, readSealedTeamSetManifest, readRetiredSealedManifest } from "../src/index.ts";
import { OpponentSheetError, readOpponentSheet } from "../src/index.ts";
import { contractSamples, SAMPLE_HASHES, sampleBytes, SAMPLES_DIR } from "../src/samples.ts";
import { exportEngineData } from "../src/engine-data.ts";
import { loadSampleEngine } from "../src/sample-engine.ts";

// The Ajv classification below compiles every contract and checks every sample: CPU-bound work that
// grows with each contract. About 1 s locally, 18.6 s on main's CI and over 30 s on a loaded runner
// (PR #219), so the budget is explicit.
const CORPUS_TEST_TIMEOUT_MS = 120_000;

const SCHEMAS = new URL("../../schema/contracts/v1/", import.meta.url);
const committed = (file: string): unknown => JSON.parse(readFileSync(join(SAMPLES_DIR, file), "utf8"));

let fresh: Record<string, unknown>;
beforeAll(async () => {
  fresh = await contractSamples(loadSampleEngine());
});

describe("the shared contract sample corpus (ADR-008 §2)", () => {
  it("matches a fresh capture: re-run scripts/capture-samples.ts and review the diff", () => {
    const files = readdirSync(join(SAMPLES_DIR, "v1"), { recursive: true, withFileTypes: true })
      .filter((e) => e.isFile())
      .map((e) => join(e.parentPath, e.name).slice(SAMPLES_DIR.length + 1));
    expect([...files, SAMPLE_HASHES].sort()).toEqual(Object.keys(fresh).sort());
    for (const [file, content] of Object.entries(fresh)) expect(committed(file), file).toEqual(content);
  });

  it("holds hashes.json byte for byte as a fresh capture writes it: keys sorted, so no builder's reorder churn (#1298)", () => {
    const text = readFileSync(join(SAMPLES_DIR, SAMPLE_HASHES), "utf8");
    expect(text).toBe(sampleBytes(fresh[SAMPLE_HASHES]));
    const keys = Object.keys(JSON.parse(text) as Record<string, string>);
    expect(keys).toEqual([...keys].sort());
    // Negative control: the same entries in another order are another file, and the comparison sees it.
    const reordered = Object.fromEntries(Object.entries(fresh[SAMPLE_HASHES] as Record<string, string>).reverse());
    expect(sampleBytes(reordered)).not.toBe(text);
  });

  // A record that is always private and holds whole games: no committed file may say so, and its tests make it from its public twin.
  const PRIVATE_TWINS: Record<string, string> = { "progress-evaluation-record-3": "progress-evaluation-record-2", "progress-game-record-2": "progress-game-record" };

  it("gives a private twin the public schema, but for its name, version and class", () => {
    const schema = (name: string) => JSON.parse(readFileSync(new URL(`${name}.schema.json`, SCHEMAS), "utf8")) as { properties: Record<string, object> };
    for (const [twin, open] of Object.entries(PRIVATE_TWINS)) {
      const own = (name: string) => ({ ...schema(name), $id: "", title: "", properties: { ...schema(name).properties, schema_version: {}, data_class: {} } });
      expect(own(twin)).toEqual(own(open));
      expect(schema(twin).properties.data_class).toMatchObject({ const: "private" });
    }
  });

  it("covers every contract, with a valid and an invalid case each", () => {
    const contracts = readdirSync(SCHEMAS).map((f) => f.replace(".schema.json", ""));
    for (const contract of contracts) {
      for (const kind of contract in PRIVATE_TWINS ? ["invalid"] : ["valid", "invalid"]) {
        expect(Object.keys(fresh).some((f) => f.startsWith(`v1/${contract}/${kind}/`)), `${contract} ${kind}`).toBe(true);
      }
    }
  });

  it("is classified by Ajv as its directory says: only invalid fails; reader-invalid is schema-valid", () => {
    // One parsed schema object per contract: Ajv compiles per object, so parsing it again for every sample recompiled it each time.
    const schemas = new Map<string, { $id: string }>();
    for (const [file, content] of Object.entries(fresh)) {
      if (file === SAMPLE_HASHES) continue;
      const [, contract, kind] = file.split("/") as [string, string, string];
      if (!schemas.has(contract)) schemas.set(contract, JSON.parse(readFileSync(new URL(`${contract}.schema.json`, SCHEMAS), "utf8")) as { $id: string });
      const schema = schemas.get(contract) as { $id: string };
      const profile = schema.$id.includes(":engine:") ? "engine-mirror" : "contract";
      expect(ajvFor(profile).validate(schema, content), file).toBe(kind !== "invalid");
    }
  }, CORPUS_TEST_TIMEOUT_MS);

  // ADR-009 section 4, test 2: schema-valid, yet readEpisode refuses each, for the named rule.
  it.each([
    [
      "v1/episode/reader-invalid/class-below-floor.json",
      "the Episode is labelled synthetic, but its own team is synthetic and its opponent's team is private: the class must be private",
    ],
    [
      "v1/episode/reader-invalid/class-below-stored-floor.json",
      "the Episode is labelled synthetic, but its collection record's class floor is private",
    ],
    ["v1/episode/reader-invalid/candidate-rule-unneeded.json", "the Episode names a candidate rule that changes none of its lists"],
    ["v1/episode/reader-invalid/sparring-synthetic.json", "a sparring Episode is private: it records a battle against a human"],
    [
      "v1/episode/reader-invalid/class-below-opponent.json",
      "the Episode is labelled synthetic, but its own team is synthetic and its opponent's team is private: the class must be private",
    ],
  ])("readEpisode refuses %s: %s", async (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    const engine = loadSampleEngine();
    const known_synthetic = sampleSyntheticFixtureHashes(engine);
    await expect(readEpisode(committed(file), { known_synthetic, engine })).rejects.toThrow(EpisodeError);
    await expect(readEpisode(committed(file), { known_synthetic, engine })).rejects.toThrow(message);
  });

  it("readEpisode accepts the sample whose list the own waiting switch changes", async () => {
    const engine = loadSampleEngine();
    const read = await readEpisode(committed("v1/episode/valid/own-waiting-switch.json"), { known_synthetic: sampleSyntheticFixtureHashes(engine), engine });
    expect(read.provenance.candidate_rule).toBe("own-waiting-switches/1");
  });

  it("holds every reader-invalid sample under its contract's directory, and each is refused above", () => {
    const readerInvalid = Object.keys(fresh).filter((f) => f.includes("/reader-invalid/"));
    expect(readerInvalid.sort()).toEqual([
      "v1/backend-admission/reader-invalid/battle-step-no-battles.json",
      "v1/backend-admission/reader-invalid/battle-step-no-tier.json",
      "v1/backend-admission/reader-invalid/battles-above-items.json",
      "v1/backend-admission/reader-invalid/count-mismatch.json",
      "v1/backend-admission/reader-invalid/counts-not-nested.json",
      "v1/backend-admission/reader-invalid/exception-at-the-mark.json",
      "v1/backend-admission/reader-invalid/exception-of-another-pair.json",
      "v1/backend-admission/reader-invalid/exception-provisional.json",
      "v1/backend-admission/reader-invalid/exception-query-level.json",
      "v1/backend-admission/reader-invalid/fresh-below-minimum.json",
      "v1/backend-admission/reader-invalid/fresh-repeated-items.json",
      "v1/backend-admission/reader-invalid/full-short-battles.json",
      "v1/backend-admission/reader-invalid/kinds-not-query-kind.json",
      "v1/backend-admission/reader-invalid/kinds-on-query-kind.json",
      "v1/backend-admission/reader-invalid/made-with-query-level.json",
      "v1/backend-admission/reader-invalid/made-with-unsorted-builds.json",
      "v1/backend-admission/reader-invalid/missing-revocation.json",
      "v1/backend-admission/reader-invalid/nineteen-exercising.json",
      "v1/backend-admission/reader-invalid/other-pin.json",
      "v1/backend-admission/reader-invalid/pair-flag.json",
      "v1/backend-admission/reader-invalid/pair-not-admitted-entity.json",
      "v1/backend-admission/reader-invalid/provisional-short-battles.json",
      "v1/backend-admission/reader-invalid/query-level-actor-mix.json",
      "v1/backend-admission/reader-invalid/query-level-tier.json",
      "v1/backend-admission/reader-invalid/rare-pair.json",
      "v1/backend-admission/reader-invalid/regression-evidence.json",
      "v1/backend-admission/reader-invalid/regression-unplayable.json",
      "v1/backend-admission/reader-invalid/revocation-past-corpus.json",
      "v1/backend-admission/reader-invalid/two-audits.json",
      "v1/backend-admission/reader-invalid/two-fresh.json",
      "v1/backend-admission/reader-invalid/unsorted-actor-mix.json",
      "v1/backend-admission/reader-invalid/unsorted-audits.json",
      "v1/backend-admission/reader-invalid/unsorted-entities.json",
      "v1/backend-admission/reader-invalid/unsorted-unplayable.json",
      "v1/backend-admission/reader-invalid/wrong-fresh-seed.json",
      "v1/backend-event/reader-invalid/arm-single-difference-native.json",
      "v1/backend-event/reader-invalid/arm-single-difference-on-ledger.json",
      "v1/backend-event/reader-invalid/canary-failure-native.json",
      "v1/backend-event/reader-invalid/canary-failure-on-ledger.json",
      "v1/backend-event/reader-invalid/cause-for-another-kind.json",
      "v1/backend-event/reader-invalid/check-of-a-mode-cause.json",
      "v1/backend-event/reader-invalid/check-overdue-native.json",
      "v1/backend-event/reader-invalid/check-overdue-on-ledger.json",
      "v1/backend-event/reader-invalid/check-without-its-state.json",
      "v1/backend-event/reader-invalid/clear-of-untainted.json",
      "v1/backend-event/reader-invalid/journal-without-owner-decision.json",
      "v1/backend-event/reader-invalid/ledger-without-hash.json",
      "v1/backend-event/reader-invalid/mode-native-on-showdown-cause.json",
      "v1/backend-event/reader-invalid/mode-with-a-state.json",
      "v1/backend-event/reader-invalid/recorded-on-mode.json",
      "v1/backend-event/reader-invalid/taint-of-later-generation.json",
      "v1/backend-event/reader-invalid/taint-unsorted.json",
      "v1/battle-state-spec/reader-invalid/encoder-reads-hidden.json",
      "v1/battle-state-spec/reader-invalid/encoder-unknown-field.json",
      "v1/battle-state-spec/reader-invalid/gate-not-seat.json",
      "v1/battle-state-spec/reader-invalid/group-mismatch.json",
      "v1/battle-state-spec/reader-invalid/groups-out-of-order.json",
      "v1/battle-state-spec/reader-invalid/mask-of-another-field.json",
      "v1/battle-state-spec/reader-invalid/masks-on-engine-field.json",
      "v1/battle-state-spec/reader-invalid/omitted-but-read.json",
      "v1/battle-state-spec/reader-invalid/opponent-reads-exact-hp.json",
      "v1/battle-state-spec/reader-invalid/opponent-reads-unprojectable.json",
      "v1/battle-state-spec/reader-invalid/projection-on-public.json",
      "v1/battle-state-spec/reader-invalid/range-overflows-dtype.json",
      "v1/battle-state-spec/reader-invalid/range-reversed.json",
      "v1/battle-state-spec/reader-invalid/reveal-missing.json",
      "v1/battle-state-spec/reader-invalid/reveal-wrong-mask.json",
      "v1/battle-state-spec/reader-invalid/seat-class-on-engine-field.json",
      "v1/battle-state-spec/reader-invalid/seat-engine-source.json",
      "v1/battle-state-spec/reader-invalid/seat-not-seat-class.json",
      "v1/battle-state-spec/reader-invalid/unknown-dim.json",
      "v1/battle-state-spec/reader-invalid/unsorted-fields.json",
      "v1/battle-state-spec/reader-invalid/unsorted-out-of-scope.json",
      "v1/battle-state-spec/reader-invalid/unsorted-reducer.json",
      "v1/battle-state-spec/reader-invalid/unused-dim.json",
      "v1/battle-state-spec/reader-invalid/world-item-missing.json",
      "v1/battle-state-spec/reader-invalid/world-item-unknown-field.json",
      "v1/battle-state-spec/reader-invalid/wrong-engine-root.json",
      "v1/battle-trace/reader-invalid/ends-early.json",
      "v1/battle-trace/reader-invalid/never-ends.json",
      "v1/battle-trace/reader-invalid/request-gap.json",
      "v1/battle-trace/reader-invalid/start-with-action.json",
      "v1/battle-trace/reader-invalid/step-without-action.json",
      "v1/battle-trace/reader-invalid/team-hash-mismatch.json",
      "v1/battle-trace/reader-invalid/wrong-winner.json",
      "v1/belief-config/reader-invalid/damage-unknown-item.json",
      "v1/belief-config/reader-invalid/damage-unknown-lasting-move.json",
      "v1/belief-config/reader-invalid/damage-unknown-move.json",
      "v1/belief-config/reader-invalid/damage-unsorted-moves.json",
      "v1/belief-config/reader-invalid/duplicate-ability.json",
      "v1/belief-config/reader-invalid/speed-unknown-item.json",
      "v1/belief-config/reader-invalid/speed-unknown-move.json",
      "v1/belief-config/reader-invalid/speed-unsorted-moves.json",
      "v1/belief-config/reader-invalid/unknown-ability.json",
      "v1/belief-config/reader-invalid/unsorted-abilities.json",
      "v1/best-response-record/reader-invalid/a-seat-not-parity.json",
      "v1/best-response-record/reader-invalid/choices-wrong-arms.json",
      "v1/best-response-record/reader-invalid/clamped-not-sum.json",
      "v1/best-response-record/reader-invalid/columns-used-over-columns.json",
      "v1/best-response-record/reader-invalid/complete-with-missing.json",
      "v1/best-response-record/reader-invalid/evaluation-dataset-is-own.json",
      "v1/best-response-record/reader-invalid/forfeits-unsorted.json",
      "v1/best-response-record/reader-invalid/game-rows-short.json",
      "v1/best-response-record/reader-invalid/games-odd.json",
      "v1/best-response-record/reader-invalid/pairs-not-half.json",
      "v1/best-response-record/reader-invalid/rank-over-own.json",
      "v1/best-response-record/reader-invalid/tally-not-rows.json",
      "v1/best-response-record/reader-invalid/worlds-not-plan.json",
      "v1/checkpoint-record/reader-invalid/duplicate-training-sets.json",
      "v1/checkpoint-record/reader-invalid/exploiter-of-self.json",
      "v1/checkpoint-record/reader-invalid/game-manifests-lack-manifest.json",
      "v1/checkpoint-record/reader-invalid/game-manifests-unsorted.json",
      "v1/checkpoint-record/reader-invalid/opponent-is-self.json",
      "v1/checkpoint-record/reader-invalid/own-model-check-another-engine.json",
      "v1/checkpoint-record/reader-invalid/own-model-check-another-ledger.json",
      "v1/checkpoint-record/reader-invalid/own-model-check-another-pin.json",
      "v1/checkpoint-record/reader-invalid/parent-is-self.json",
      "v1/checkpoint-record/reader-invalid/simulators-duplicate.json",
      "v1/checkpoint-record/reader-invalid/simulators-routed-unsorted.json",
      "v1/checkpoint-record/reader-invalid/simulators-unsorted.json",
      "v1/checkpoint-record/reader-invalid/unsorted-league-opponents.json",
      "v1/clone-run-config/reader-invalid/heads-do-not-divide-width.json",
      "v1/clone-run-config/reader-invalid/picks-exceed-team.json",
      "v1/clone-run-config/reader-invalid/situation-weights-no-recent-history.json",
      "v1/clone-run-config/reader-invalid/situation-weights-no-threat-rows.json",
      "v1/damage-aware-config-2/reader-invalid/other-format.json",
      "v1/damage-aware-config/reader-invalid/other-format.json",
      "v1/damage-aware-config/reader-invalid/situational-without-engine-convention.json",
      "v1/damage-aware-config/reader-invalid/stall-failure-cost-without-success-scaling.json",
      "v1/damage-aware-config/reader-invalid/stall-tie-break-without-stall-failure-cost.json",
      "v1/damage-aware-config/reader-invalid/stat-points-over-limit.json",
      "v1/damage-aware-config/reader-invalid/success-scaling-without-situational.json",
      "v1/damage-aware-config/reader-invalid/unknown-fixed-item.json",
      "v1/damage-aware-config/reader-invalid/unknown-nature.json",
      "v1/engine-data-2/reader-invalid/duplicate-condition.json",
      "v1/engine-data-2/reader-invalid/unsorted-conditions.json",
      "v1/engine-data/reader-invalid/dangling-type.json",
      "v1/engine-data/reader-invalid/duplicate-species.json",
      "v1/engine-data/reader-invalid/short-damage-row.json",
      "v1/engine-data/reader-invalid/unsorted-species.json",
      "v1/episode/reader-invalid/candidate-rule-unneeded.json",
      "v1/episode/reader-invalid/class-below-floor.json",
      "v1/episode/reader-invalid/class-below-opponent.json",
      "v1/episode/reader-invalid/class-below-stored-floor.json",
      "v1/episode/reader-invalid/sparring-synthetic.json",
      "v1/evaluation-parameters/reader-invalid/alpha-not-whole-ppm.json",
      "v1/evaluation-parameters/reader-invalid/b-boot-too-small.json",
      "v1/evaluation-parameters/reader-invalid/n-teams-below-floor.json",
      "v1/evaluation-parameters/reader-invalid/n-teams-without-floor.json",
      "v1/evaluation-parameters/reader-invalid/r-cov-too-small.json",
      "v1/evaluation-parameters/reader-invalid/seen-and-held-out.json",
      "v1/evaluation-parameters/reader-invalid/unsorted-baselines.json",
      "v1/evaluation-plan/reader-invalid/baseline-with-lineage.json",
      "v1/evaluation-plan/reader-invalid/candidate-roles-swapped.json",
      "v1/evaluation-plan/reader-invalid/unsorted-opponents.json",
      "v1/evaluation-register-entry/reader-invalid/failed-without-reason.json",
      "v1/evaluation-register-entry/reader-invalid/impossible-date.json",
      "v1/evaluation-register-entry/reader-invalid/reported-without-outcome-hash.json",
      "v1/evaluation-register-entry/reader-invalid/unsorted-affected-candidates.json",
      "v1/evaluation-run-manifest/reader-invalid/duplicate.json",
      "v1/evaluation-run-manifest/reader-invalid/unsorted.json",
      "v1/ladder-record/reader-invalid/anchors-unsorted.json",
      "v1/ladder-record/reader-invalid/cell-pairs-not-sum.json",
      "v1/ladder-record/reader-invalid/cell-plays-itself.json",
      "v1/ladder-record/reader-invalid/cell-score-sum-off-step.json",
      "v1/ladder-record/reader-invalid/cell-score-sum-wrong.json",
      "v1/ladder-record/reader-invalid/cell-unknown-member.json",
      "v1/ladder-record/reader-invalid/cell-unknown-opponent.json",
      "v1/ladder-record/reader-invalid/cells-unsorted.json",
      "v1/ladder-record/reader-invalid/copy-after-health.json",
      "v1/ladder-record/reader-invalid/copy-anchor-minimum-wrong.json",
      "v1/ladder-record/reader-invalid/copy-donor-anchor-below-loser.json",
      "v1/ladder-record/reader-invalid/copy-donor-not-top.json",
      "v1/ladder-record/reader-invalid/copy-loser-is-donor.json",
      "v1/ladder-record/reader-invalid/copy-lower-bound-too-low.json",
      "v1/ladder-record/reader-invalid/copy-pairs-not-cell.json",
      "v1/ladder-record/reader-invalid/copy-roots-after-wrong.json",
      "v1/ladder-record/reader-invalid/copy-roots-before-wrong.json",
      "v1/ladder-record/reader-invalid/copy-shares-do-not-sum.json",
      "v1/ladder-record/reader-invalid/copy-unknown-member.json",
      "v1/ladder-record/reader-invalid/cyclic-more-than-triples.json",
      "v1/ladder-record/reader-invalid/duplicate-cell.json",
      "v1/ladder-record/reader-invalid/first-selection-health.json",
      "v1/ladder-record/reader-invalid/health-duplicate.json",
      "v1/ladder-record/reader-invalid/health-names-loser.json",
      "v1/ladder-record/reader-invalid/health-unknown-member.json",
      "v1/ladder-record/reader-invalid/health-unsorted.json",
      "v1/ladder-record/reader-invalid/lower-above-upper.json",
      "v1/ladder-record/reader-invalid/member-missing-anchor-cell.json",
      "v1/ladder-record/reader-invalid/members-unsorted.json",
      "v1/ladder-record/reader-invalid/reference-anchor-missing.json",
      "v1/ladder-record/reader-invalid/reference-anchor-moved.json",
      "v1/ladder-record/reader-invalid/shares-do-not-sum.json",
      "v1/ladder-record/reader-invalid/snapshot-id-mismatch.json",
      "v1/ladder-record/reader-invalid/snapshot-lower-above-upper.json",
      "v1/ladder-record/reader-invalid/snapshot-not-before-generation.json",
      "v1/ladder-record/reader-invalid/snapshot-unknown-member.json",
      "v1/ladder-record/reader-invalid/snapshots-unsorted.json",
      "v1/ladder-record/reader-invalid/two-copies.json",
      "v1/ladder-record/reader-invalid/window-end-not-generation.json",
      "v1/ladder-record/reader-invalid/window-start-wrong.json",
      "v1/league-run-record-2/reader-invalid/duplicate-member.json",
      "v1/league-run-record-2/reader-invalid/member-baseline-decisions-exceed.json",
      "v1/league-run-record-2/reader-invalid/member-baseline-games-disagree.json",
      "v1/league-run-record-2/reader-invalid/member-baseline-not-an-opponent.json",
      "v1/league-run-record-2/reader-invalid/member-baseline-probe-runs-exceed-queries.json",
      "v1/league-run-record-2/reader-invalid/member-baselines-unsorted.json",
      "v1/league-run-record-2/reader-invalid/member-causes-do-not-sum.json",
      "v1/league-run-record-2/reader-invalid/member-causes-missing.json",
      "v1/league-run-record-2/reader-invalid/member-causes-unsorted.json",
      "v1/league-run-record-2/reader-invalid/member-causes-without-forfeits.json",
      "v1/league-run-record-2/reader-invalid/member-counts-disagree.json",
      "v1/league-run-record-2/reader-invalid/member-duplicate-opponent.json",
      "v1/league-run-record-2/reader-invalid/member-episodes-disagree.json",
      "v1/league-run-record-2/reader-invalid/member-episodes-ignore-self-play.json",
      "v1/league-run-record-2/reader-invalid/member-opponents-games-do-not-sum.json",
      "v1/league-run-record-2/reader-invalid/member-opponents-played-do-not-sum.json",
      "v1/league-run-record-2/reader-invalid/member-opponents-unsorted.json",
      "v1/league-run-record-2/reader-invalid/members-unsorted-numeric.json",
      "v1/league-run-record-2/reader-invalid/members-unsorted.json",
      "v1/league-run-record-2/reader-invalid/opponent-member-unknown.json",
      "v1/league-run-record-2/reader-invalid/opponent-played-exceeds-games.json",
      "v1/league-run-record-2/reader-invalid/opponent-policy-is-not-the-members.json",
      "v1/league-run-record-2/reader-invalid/self-entry-wrong-policy.json",
      "v1/league-run-record-2/reader-invalid/symmetry-games-differ.json",
      "v1/league-run-record-2/reader-invalid/symmetry-missing.json",
      "v1/league-run-record-2/reader-invalid/symmetry-played-differ.json",
      "v1/league-run-record-2/reader-invalid/total-cause-above-members-sum.json",
      "v1/league-run-record-2/reader-invalid/total-cause-not-a-members.json",
      "v1/league-run-record-2/reader-invalid/total-causes-do-not-sum.json",
      "v1/league-run-record-2/reader-invalid/total-causes-missing.json",
      "v1/league-run-record-2/reader-invalid/total-causes-without-forfeits.json",
      "v1/league-run-record-2/reader-invalid/total-counts-disagree.json",
      "v1/league-run-record-2/reader-invalid/total-episodes-differs.json",
      "v1/league-run-record-2/reader-invalid/total-games-differs.json",
      "v1/league-run-record-2/reader-invalid/total-games-is-the-members-sum.json",
      "v1/league-run-record-2/reader-invalid/total-played-differs.json",
      "v1/league-run-record/reader-invalid/baseline-decisions-exceed.json",
      "v1/league-run-record/reader-invalid/baseline-duplicate.json",
      "v1/league-run-record/reader-invalid/baseline-games-disagree.json",
      "v1/league-run-record/reader-invalid/baseline-not-an-opponent.json",
      "v1/league-run-record/reader-invalid/baseline-probe-runs-exceed-queries.json",
      "v1/league-run-record/reader-invalid/baseline-refusals-exceed-queries.json",
      "v1/league-run-record/reader-invalid/baseline-unsupported-exceed-queries.json",
      "v1/league-run-record/reader-invalid/baselines-unsorted.json",
      "v1/league-run-record/reader-invalid/causes-do-not-sum.json",
      "v1/league-run-record/reader-invalid/counts-disagree.json",
      "v1/league-run-record/reader-invalid/duplicate-cause.json",
      "v1/league-run-record/reader-invalid/duplicate-opponent.json",
      "v1/league-run-record/reader-invalid/episodes-not-two-per-game.json",
      "v1/league-run-record/reader-invalid/manifests-unsorted.json",
      "v1/league-run-record/reader-invalid/native-divergences-exceed-shadow.json",
      "v1/league-run-record/reader-invalid/native-exposure-half.json",
      "v1/league-run-record/reader-invalid/native-exposure-max-wrong.json",
      "v1/league-run-record/reader-invalid/native-games-do-not-sum.json",
      "v1/league-run-record/reader-invalid/native-shadow-exceeds-native.json",
      "v1/league-run-record/reader-invalid/native-shadow-unadmitted-exceeds.json",
      "v1/league-run-record/reader-invalid/native-sum-below-games.json",
      "v1/league-run-record/reader-invalid/native-sum-without-games.json",
      "v1/league-run-record/reader-invalid/native-unadmitted-exceeds-native.json",
      "v1/league-run-record/reader-invalid/opponents-do-not-sum.json",
      "v1/league-run-record/reader-invalid/refused-skips-do-not-sum.json",
      "v1/league-run-record/reader-invalid/refused-skips-exceed-native.json",
      "v1/league-run-record/reader-invalid/regimes-do-not-sum.json",
      "v1/league-run-record/reader-invalid/regimes-without-manifests.json",
      "v1/league-run-record/reader-invalid/skips-do-not-sum.json",
      "v1/league-run-record/reader-invalid/unsorted-causes.json",
      "v1/league-run-record/reader-invalid/unsorted-opponents.json",
      "v1/mechanics-config/reader-invalid/unsorted-ko-non-blockers.json",
      "v1/mechanics-config/reader-invalid/unsorted-removed-rule-ids.json",
      "v1/mechanics-query/reader-invalid/ability-on-a-speed-order.json",
      "v1/mechanics-query/reader-invalid/history-attacker-undeclared.json",
      "v1/mechanics-query/reader-invalid/history-volatile-without-turn.json",
      "v1/mechanics-query/reader-invalid/move-outcome-asked-a-switch.json",
      "v1/mechanics-query/reader-invalid/move-outcome-target-undeclared.json",
      "v1/mechanics-result/reader-invalid/unsorted-gap-ids.json",
      "v1/move-class-table/reader-invalid/duplicate-id.json",
      "v1/move-class-table/reader-invalid/foreign-move.json",
      "v1/move-class-table/reader-invalid/stale-engine-data-hash.json",
      "v1/move-class-table/reader-invalid/status-incomplete.json",
      "v1/move-class-table/reader-invalid/unsorted-class.json",
      "v1/native-check-result/reader-invalid/battles-without-steps.json",
      "v1/native-check-result/reader-invalid/blocks-without-a-sheet.json",
      "v1/native-check-result/reader-invalid/class-above-all-steps.json",
      "v1/native-check-result/reader-invalid/classes-unsorted.json",
      "v1/native-check-result/reader-invalid/difference-of-an-unplayable-battle.json",
      "v1/native-check-result/reader-invalid/difference-outside-the-range.json",
      "v1/native-check-result/reader-invalid/differences-not-listed.json",
      "v1/native-check-result/reader-invalid/differences-unsorted.json",
      "v1/native-check-result/reader-invalid/differing-without-entities.json",
      "v1/native-check-result/reader-invalid/entities-unsorted.json",
      "v1/native-check-result/reader-invalid/entities-without-a-difference.json",
      "v1/native-check-result/reader-invalid/entity-in-more-battles-than-are-left.json",
      "v1/native-check-result/reader-invalid/entity-in-more-battles-than-differ.json",
      "v1/native-check-result/reader-invalid/entity-of-a-battle-that-does-not-differ.json",
      "v1/native-check-result/reader-invalid/extra-steps-in-the-declared-range.json",
      "v1/native-check-result/reader-invalid/first-difference-without-an-entity.json",
      "v1/native-check-result/reader-invalid/more-blocks-refused-than-read.json",
      "v1/native-check-result/reader-invalid/open-battles-without-a-format.json",
      "v1/native-check-result/reader-invalid/range-descends.json",
      "v1/native-check-result/reader-invalid/range-not-filled.json",
      "v1/native-check-result/reader-invalid/two-differences-of-one-battle.json",
      "v1/opponent-sheet/reader-invalid/belief-sheet-source.json",
      "v1/opponent-sheet/reader-invalid/brought-unknown-nonzero.json",
      "v1/opponent-sheet/reader-invalid/duplicate-entry.json",
      "v1/opponent-sheet/reader-invalid/engine-sheet-predicted-field.json",
      "v1/opponent-sheet/reader-invalid/other-ppm-wrong.json",
      "v1/opponent-sheet/reader-invalid/refusal-not-unknown.json",
      "v1/opponent-sheet/reader-invalid/refusal-on-sheet.json",
      "v1/opponent-sheet/reader-invalid/revealed-only-predicted.json",
      "v1/opponent-sheet/reader-invalid/revealed-two-entries.json",
      "v1/opponent-sheet/reader-invalid/slots-known-over-certain.json",
      "v1/opponent-sheet/reader-invalid/unknown-with-entries.json",
      "v1/opponent-sheet/reader-invalid/unsorted-entries.json",
      "v1/policy-handshake/reader-invalid/duplicate-contracts.json",
      "v1/policy-handshake/reader-invalid/unsorted-checkpoints.json",
      "v1/policy-handshake/reader-invalid/unsorted-contracts.json",
      "v1/policy-query/reader-invalid/duplicate-candidate.json",
      "v1/policy-query/reader-invalid/evaluate-duplicate-candidate.json",
      "v1/policy-query/reader-invalid/features-2-array-under-1.json",
      "v1/policy-query/reader-invalid/features-2-foe-priorities-unsorted.json",
      "v1/policy-query/reader-invalid/features-2-foreign-own.json",
      "v1/policy-query/reader-invalid/features-2-missing-array.json",
      "v1/policy-query/reader-invalid/features-2-missing-foe-priority.json",
      "v1/policy-query/reader-invalid/features-2-missing-own-priority.json",
      "v1/policy-query/reader-invalid/features-2-missing-speed-row.json",
      "v1/policy-query/reader-invalid/features-2-priorities-unsorted.json",
      "v1/policy-query/reader-invalid/features-2-speeds-duplicate.json",
      "v1/policy-query/reader-invalid/features-2-threats-unsorted.json",
      "v1/policy-query/reader-invalid/features-3-belief-foreign-own.json",
      "v1/policy-query/reader-invalid/features-3-belief-repeats-revealed.json",
      "v1/policy-query/reader-invalid/features-3-belief-under-2.json",
      "v1/policy-query/reader-invalid/features-3-belief-unsorted.json",
      "v1/policy-query/reader-invalid/features-3-missing-belief-threats.json",
      "v1/policy-query/reader-invalid/features-3-refused-under-2.json",
      "v1/policy-query/reader-invalid/features-3-refused-with-rows.json",
      "v1/policy-query/reader-invalid/features-duplicate-row.json",
      "v1/policy-query/reader-invalid/features-missing-row.json",
      "v1/policy-query/reader-invalid/features-outcome-assumed-with-revealed.json",
      "v1/policy-query/reader-invalid/features-outcome-duplicate.json",
      "v1/policy-query/reader-invalid/features-outcome-foreign-part.json",
      "v1/policy-query/reader-invalid/features-outcome-history-unknown-under-2.json",
      "v1/policy-query/reader-invalid/features-outcome-missing-array.json",
      "v1/policy-query/reader-invalid/features-outcome-missing-move-branch.json",
      "v1/policy-query/reader-invalid/features-outcome-missing-part.json",
      "v1/policy-query/reader-invalid/features-outcome-missing-speeds.json",
      "v1/policy-query/reader-invalid/features-outcome-missing-switch-branch.json",
      "v1/policy-query/reader-invalid/features-outcome-precondition-mismatch.json",
      "v1/policy-query/reader-invalid/features-outcome-success-mismatch.json",
      "v1/policy-query/reader-invalid/features-outcome-switch-with-foe-move.json",
      "v1/policy-query/reader-invalid/features-outcome-under-2.json",
      "v1/policy-query/reader-invalid/features-outcome-unsorted.json",
      "v1/policy-query/reader-invalid/features-unsorted.json",
      "v1/policy-query/reader-invalid/identity-differs.json",
      "v1/policy-query/reader-invalid/no-candidates.json",
      "v1/policy-query/reader-invalid/opponent-sheet-unsorted.json",
      "v1/policy-query/reader-invalid/temperature-explicit-default.json",
      "v1/policy-query/reader-invalid/value-with-candidates.json",
      "v1/policy-query/reader-invalid/value-with-features.json",
      "v1/policy-query/reader-invalid/value-with-sheet.json",
      "v1/preview-solve-config/reader-invalid/exact-support-with-iterations.json",
      "v1/preview-solve-config/reader-invalid/iterative-without-iterations.json",
      "v1/preview-solve-config/reader-invalid/min-valid-over-n.json",
      "v1/private-snapshot-manifest/reader-invalid/active-rows-over-rows.json",
      "v1/private-snapshot-manifest/reader-invalid/both-parent-and-first.json",
      "v1/private-snapshot-manifest/reader-invalid/cell-not-active-sum.json",
      "v1/private-snapshot-manifest/reader-invalid/cells-out-of-order.json",
      "v1/private-snapshot-manifest/reader-invalid/counts-not-shard-rows.json",
      "v1/private-snapshot-manifest/reader-invalid/duplicate-shard.json",
      "v1/private-snapshot-manifest/reader-invalid/neither-parent-nor-first.json",
      "v1/private-snapshot-manifest/reader-invalid/ranges-do-not-tile.json",
      "v1/private-snapshot-manifest/reader-invalid/ranges-out-of-order.json",
      "v1/private-snapshot-manifest/reader-invalid/records-active-not-cells.json",
      "v1/private-snapshot-manifest/reader-invalid/rows-not-range-sum.json",
      "v1/private-snapshot-manifest/reader-invalid/shard-index-not-position.json",
      "v1/private-snapshot-manifest/reader-invalid/shards-out-of-order.json",
      "v1/private-snapshot-manifest/reader-invalid/unlisted-active-cell.json",
      "v1/private-snapshot-manifest/reader-invalid/wrong-logical-hash.json",
      "v1/private-team-record/reader-invalid/canonical-hash-mismatch.json",
      "v1/private-team-record/reader-invalid/duplicate-label-ids.json",
      "v1/private-team-record/reader-invalid/duplicate-tags.json",
      "v1/private-team-record/reader-invalid/first-revision-supersedes.json",
      "v1/private-team-record/reader-invalid/later-revision-no-predecessor.json",
      "v1/private-team-record/reader-invalid/team-hash-mismatch.json",
      "v1/private-team-record/reader-invalid/unsorted-tags.json",
      "v1/private-test-record/reader-invalid/baseline-with-checkpoints.json",
      "v1/private-test-record/reader-invalid/counts-not-games.json",
      "v1/private-test-record/reader-invalid/dataset-hash-on-staging.json",
      "v1/private-test-record/reader-invalid/forfeits-over-losses.json",
      "v1/private-test-record/reader-invalid/forfeits-unsorted.json",
      "v1/private-test-record/reader-invalid/games-not-twice-pairs.json",
      "v1/private-test-record/reader-invalid/histogram-not-pairs.json",
      "v1/private-test-record/reader-invalid/histogram-not-score.json",
      "v1/private-test-record/reader-invalid/holdout-on-staging.json",
      "v1/private-test-record/reader-invalid/match-games-not-plan.json",
      "v1/private-test-record/reader-invalid/match-id-not-opponent-mode.json",
      "v1/private-test-record/reader-invalid/match-twice.json",
      "v1/private-test-record/reader-invalid/matches-unsorted.json",
      "v1/private-test-record/reader-invalid/pair-without-checkpoints.json",
      "v1/private-test-record/reader-invalid/pairs-over-half.json",
      "v1/private-test-record/reader-invalid/private-pair-on-staging.json",
      "v1/private-test-record/reader-invalid/private-pair-on-whole-snapshot.json",
      "v1/private-test-record/reader-invalid/snapshot-hash-on-staging.json",
      "v1/private-test-record/reader-invalid/snapshot-without-hash.json",
      "v1/private-test-record/reader-invalid/turn-cap-over-ties.json",
      "v1/private-test-record/reader-invalid/unknown-baseline.json",
      "v1/progress-evaluation-record-2/reader-invalid/ablation-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/ablation-not-earlier.json",
      "v1/progress-evaluation-record-2/reader-invalid/ablation-vs-anchor.json",
      "v1/progress-evaluation-record-2/reader-invalid/anchor-games-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/anchor-games-odd.json",
      "v1/progress-evaluation-record-2/reader-invalid/anchor-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/anchor-not-earlier.json",
      "v1/progress-evaluation-record-2/reader-invalid/anchor-plan-without-match.json",
      "v1/progress-evaluation-record-2/reader-invalid/baseline-counts-disagree.json",
      "v1/progress-evaluation-record-2/reader-invalid/baseline-identities-differ.json",
      "v1/progress-evaluation-record-2/reader-invalid/baseline-on-other-match.json",
      "v1/progress-evaluation-record-2/reader-invalid/baseline-probe-runs-exceed-queries.json",
      "v1/progress-evaluation-record-2/reader-invalid/baseline-row-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/budget-on-plain-record.json",
      "v1/progress-evaluation-record-2/reader-invalid/control-counts-on-baseline.json",
      "v1/progress-evaluation-record-2/reader-invalid/control-mode-differs.json",
      "v1/progress-evaluation-record-2/reader-invalid/control-other-identity.json",
      "v1/progress-evaluation-record-2/reader-invalid/control-row-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/control-searches.json",
      "v1/progress-evaluation-record-2/reader-invalid/control-without-search.json",
      "v1/progress-evaluation-record-2/reader-invalid/counts-disagree.json",
      "v1/progress-evaluation-record-2/reader-invalid/evaluation-dataset-is-own.json",
      "v1/progress-evaluation-record-2/reader-invalid/extra-mode-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/extra-mode-name-without-settings.json",
      "v1/progress-evaluation-record-2/reader-invalid/extra-mode-on-anchor.json",
      "v1/progress-evaluation-record-2/reader-invalid/extra-mode-on-argmax.json",
      "v1/progress-evaluation-record-2/reader-invalid/extra-mode-on-previous.json",
      "v1/progress-evaluation-record-2/reader-invalid/extra-mode-run-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/manifests-without-open-match.json",
      "v1/progress-evaluation-record-2/reader-invalid/odd-games.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-manifests-lack-closed.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-manifests-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-manifests-one-format.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-manifests-other-commit.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-manifests-unsorted.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-name-without-field.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-stated-closed.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-vs-anchor.json",
      "v1/progress-evaluation-record-2/reader-invalid/open-with-sheet-counts.json",
      "v1/progress-evaluation-record-2/reader-invalid/pair-is-game.json",
      "v1/progress-evaluation-record-2/reader-invalid/pairs-used-wrong.json",
      "v1/progress-evaluation-record-2/reader-invalid/plan-label-is-run-id.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-budget-below-preview.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-control-counts-on-baseline.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-control-mode-differs.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-control-other-identity.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-control-row-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-control-solves.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-control-without-solve.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-counts-disagree.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-mixed-with-plain.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-no-budget.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-on-plain-match.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-refusals-over-fallbacks.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-row-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-solved-over-previews.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-unsorted-refusals.json",
      "v1/progress-evaluation-record-2/reader-invalid/psolve-with-search.json",
      "v1/progress-evaluation-record-2/reader-invalid/rows-incomplete.json",
      "v1/progress-evaluation-record-2/reader-invalid/run-games-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/run-games-odd.json",
      "v1/progress-evaluation-record-2/reader-invalid/run-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/run-plan-without-match.json",
      "v1/progress-evaluation-record-2/reader-invalid/run-same-run-id.json",
      "v1/progress-evaluation-record-2/reader-invalid/search-counts-disagree.json",
      "v1/progress-evaluation-record-2/reader-invalid/search-misnamed.json",
      "v1/progress-evaluation-record-2/reader-invalid/search-mixed-with-plain.json",
      "v1/progress-evaluation-record-2/reader-invalid/search-more-fallbacks-than-decisions.json",
      "v1/progress-evaluation-record-2/reader-invalid/search-on-plain-match.json",
      "v1/progress-evaluation-record-2/reader-invalid/search-row-missing.json",
      "v1/progress-evaluation-record-2/reader-invalid/search-unsorted-table.json",
      "v1/progress-evaluation-record-2/reader-invalid/seat-wrong.json",
      "v1/progress-evaluation-record-2/reader-invalid/sheet-counts-disagree.json",
      "v1/progress-evaluation-record-2/reader-invalid/sheet-on-rows-only.json",
      "v1/progress-evaluation-record-2/reader-invalid/sheet-refusals-do-not-add-up.json",
      "v1/progress-evaluation-record-2/reader-invalid/sheet-refused-over-requests.json",
      "v1/progress-evaluation-record-2/reader-invalid/sheet-row-missing.json",
      "v1/progress-evaluation-record/reader-invalid/counts-disagree.json",
      "v1/progress-evaluation-record/reader-invalid/forfeits-disagree.json",
      "v1/progress-evaluation-record/reader-invalid/hash-count-wrong.json",
      "v1/progress-evaluation-record/reader-invalid/hashes-unsorted.json",
      "v1/progress-evaluation-record/reader-invalid/pairs-used-wrong.json",
      "v1/progress-evaluation-record/reader-invalid/rows-incomplete.json",
      "v1/progress-evaluation-record/reader-invalid/seat-wrong.json",
      "v1/progress-evaluation-record/reader-invalid/turn-cap-ties-wrong.json",
      "v1/progress-evaluation-record/reader-invalid/unsorted-matches.json",
      "v1/progress-game-record/reader-invalid/baseline-decisions-differ.json",
      "v1/progress-game-record/reader-invalid/baseline-missing.json",
      "v1/progress-game-record/reader-invalid/baseline-seat-wrong.json",
      "v1/progress-game-record/reader-invalid/chosen-not-candidate.json",
      "v1/progress-game-record/reader-invalid/log-hash-wrong.json",
      "v1/progress-game-record/reader-invalid/pair-seed-wrong.json",
      "v1/progress-game-record/reader-invalid/pair-wrong.json",
      "v1/progress-game-record/reader-invalid/plan-label-is-run-id.json",
      "v1/progress-game-record/reader-invalid/plan-label-seed-from-run-id.json",
      "v1/progress-game-record/reader-invalid/plan-label-without-pair.json",
      "v1/progress-game-record/reader-invalid/psolve-control-other-identity.json",
      "v1/progress-game-record/reader-invalid/psolve-control-same-seat.json",
      "v1/progress-game-record/reader-invalid/psolve-control-solves.json",
      "v1/progress-game-record/reader-invalid/psolve-control-without-solve.json",
      "v1/progress-game-record/reader-invalid/psolve-decisions-differ.json",
      "v1/progress-game-record/reader-invalid/search-control-other-identity.json",
      "v1/progress-game-record/reader-invalid/search-control-same-seat.json",
      "v1/progress-game-record/reader-invalid/search-control-without-search.json",
      "v1/progress-game-record/reader-invalid/search-decisions-differ.json",
      "v1/progress-game-record/reader-invalid/seed-wrong.json",
      "v1/progress-game-record/reader-invalid/team-hash-wrong.json",
      "v1/retired-sealed-manifest/reader-invalid/seed-is-salt.json",
      "v1/role-set-table/reader-invalid/duplicate-sets.json",
      "v1/role-set-table/reader-invalid/foreign-ability.json",
      "v1/role-set-table/reader-invalid/foreign-move.json",
      "v1/role-set-table/reader-invalid/stale-vocabulary-hash.json",
      "v1/role-set-table/reader-invalid/unknown-species.json",
      "v1/role-set-table/reader-invalid/unsorted-moves.json",
      "v1/role-set-table/reader-invalid/unsorted-sets.json",
      "v1/role-set-table/reader-invalid/unsorted-species.json",
      "v1/run-archive-index/reader-invalid/checkpoint-other-name.json",
      "v1/run-archive-index/reader-invalid/duplicate-path.json",
      "v1/run-archive-index/reader-invalid/file-is-directory-by-case.json",
      "v1/run-archive-index/reader-invalid/file-is-directory.json",
      "v1/run-archive-index/reader-invalid/files-unsorted.json",
      "v1/run-archive-index/reader-invalid/first-with-previous.json",
      "v1/run-archive-index/reader-invalid/later-without-previous.json",
      "v1/run-archive-index/reader-invalid/left-out-and-archived.json",
      "v1/run-archive-index/reader-invalid/left-out-learner-state.json",
      "v1/run-archive-index/reader-invalid/left-out-other-generation.json",
      "v1/run-archive-index/reader-invalid/left-out-unsafe-path.json",
      "v1/run-archive-index/reader-invalid/left-out-unsorted.json",
      "v1/run-archive-index/reader-invalid/long-last-segment.json",
      "v1/run-archive-index/reader-invalid/no-manifest.json",
      "v1/run-archive-index/reader-invalid/no-run-config.json",
      "v1/run-archive-index/reader-invalid/other-generation-summary.json",
      "v1/run-archive-index/reader-invalid/other-generation.json",
      "v1/run-archive-index/reader-invalid/other-run-file.json",
      "v1/run-archive-index/reader-invalid/path-absolute.json",
      "v1/run-archive-index/reader-invalid/path-backslash.json",
      "v1/run-archive-index/reader-invalid/path-parent-segment.json",
      "v1/run-archive-index/reader-invalid/paths-differ-by-case.json",
      "v1/run-archive-index/reader-invalid/records-kept-and-not.json",
      "v1/run-archive-index/reader-invalid/run-record-in-a-directory.json",
      "v1/run-archive-index/reader-invalid/short-segment.json",
      "v1/run-archive-index/reader-invalid/sizes-differ.json",
      "v1/run-campaign-files/reader-invalid/dataset-twice.json",
      "v1/run-campaign-files/reader-invalid/datasets-unsorted.json",
      "v1/run-campaign-files/reader-invalid/file-is-a-directory.json",
      "v1/run-campaign-files/reader-invalid/file-twice.json",
      "v1/run-campaign-files/reader-invalid/files-unsorted.json",
      "v1/run-campaign-files/reader-invalid/lists-a-log.json",
      "v1/run-campaign-files/reader-invalid/lists-itself.json",
      "v1/run-campaign-files/reader-invalid/lists-the-lock.json",
      "v1/run-campaign-files/reader-invalid/path-absolute.json",
      "v1/run-campaign-files/reader-invalid/path-parent-segment.json",
      "v1/run-campaign-files/reader-invalid/paths-differ-by-case.json",
      "v1/run-input-manifest/reader-invalid/config-file-unlisted.json",
      "v1/run-input-manifest/reader-invalid/config-file-unsafe.json",
      "v1/run-input-manifest/reader-invalid/config-inside-dataset.json",
      "v1/run-input-manifest/reader-invalid/dataset-dir-empty.json",
      "v1/run-input-manifest/reader-invalid/dataset-dir-is-file.json",
      "v1/run-input-manifest/reader-invalid/dataset-dir-unsafe.json",
      "v1/run-input-manifest/reader-invalid/duplicate-path.json",
      "v1/run-input-manifest/reader-invalid/file-is-directory-by-case.json",
      "v1/run-input-manifest/reader-invalid/file-is-directory.json",
      "v1/run-input-manifest/reader-invalid/files-unsorted.json",
      "v1/run-input-manifest/reader-invalid/path-absolute.json",
      "v1/run-input-manifest/reader-invalid/path-backslash.json",
      "v1/run-input-manifest/reader-invalid/path-dot-segment.json",
      "v1/run-input-manifest/reader-invalid/path-empty-segment.json",
      "v1/run-input-manifest/reader-invalid/path-parent-segment.json",
      "v1/run-input-manifest/reader-invalid/path-space.json",
      "v1/run-input-manifest/reader-invalid/path-trailing-slash.json",
      "v1/run-input-manifest/reader-invalid/paths-differ-by-case.json",
      "v1/run-watch-record/reader-invalid/file-of-no-accepted-stop.json",
      "v1/run-watch-record/reader-invalid/first-with-previous.json",
      "v1/run-watch-record/reader-invalid/later-without-previous.json",
      "v1/run-watch-record/reader-invalid/result-after-the-last-match.json",
      "v1/run-watch-record/reader-invalid/result-twice.json",
      "v1/run-watch-record/reader-invalid/results-unordered.json",
      "v1/run-watch-record/reader-invalid/stop-after-the-record.json",
      "v1/scripted-head-to-head-record/reader-invalid/a-seat-not-parity.json",
      "v1/scripted-head-to-head-record/reader-invalid/arm-counts-not-sum.json",
      "v1/scripted-head-to-head-record/reader-invalid/belief-missing-on-v2.json",
      "v1/scripted-head-to-head-record/reader-invalid/belief-on-v1.json",
      "v1/scripted-head-to-head-record/reader-invalid/belief-row-missing.json",
      "v1/scripted-head-to-head-record/reader-invalid/belief-totals-not-sum.json",
      "v1/scripted-head-to-head-record/reader-invalid/counts-missing-on-damage-arm.json",
      "v1/scripted-head-to-head-record/reader-invalid/counts-on-rule-arm.json",
      "v1/scripted-head-to-head-record/reader-invalid/forfeits-unsorted.json",
      "v1/scripted-head-to-head-record/reader-invalid/game-rows-short.json",
      "v1/scripted-head-to-head-record/reader-invalid/games-odd.json",
      "v1/scripted-head-to-head-record/reader-invalid/identity-missing-on-damage-arm.json",
      "v1/scripted-head-to-head-record/reader-invalid/pair-not-half-game.json",
      "v1/scripted-head-to-head-record/reader-invalid/pairs-not-half.json",
      "v1/scripted-head-to-head-record/reader-invalid/previews-over-decisions.json",
      "v1/scripted-head-to-head-record/reader-invalid/probe-runs-over-queries.json",
      "v1/scripted-head-to-head-record/reader-invalid/refusals-over-decisions.json",
      "v1/scripted-head-to-head-record/reader-invalid/refusals-unsorted.json",
      "v1/scripted-head-to-head-record/reader-invalid/result-not-rows.json",
      "v1/scripted-head-to-head-record/reader-invalid/row-counts-missing.json",
      "v1/scripted-head-to-head-record/reader-invalid/same-arm-twice.json",
      "v1/scripted-head-to-head-record/reader-invalid/wins-not-games.json",
      "v1/sealed-set-commitment/reader-invalid/strata-sum-mismatch.json",
      "v1/sealed-set-commitment/reader-invalid/unsorted-strata.json",
      "v1/sealed-team-set-manifest/reader-invalid/quota-sum-mismatch.json",
      "v1/sealed-team-set-manifest/reader-invalid/unsorted-strata.json",
      "v1/search-config/reader-invalid/inexact-uniform-share.json",
      "v1/search-config/reader-invalid/k-max-without-slot-cover.json",
      "v1/search-config/reader-invalid/min-worlds-over-n.json",
      "v1/search-config/reader-invalid/no-uniform-without-full-weight.json",
      "v1/search-config/reader-invalid/slot-cover-top-k-differs.json",
      "v1/search-config/reader-invalid/slot-cover-without-k-max.json",
      "v1/share-manifest/reader-invalid/audit-finds-more-than-it-compares.json",
      "v1/share-manifest/reader-invalid/audits-compare-more-than-there-is.json",
      "v1/share-manifest/reader-invalid/extra-audit-finds-more-than-it-compares.json",
      "v1/share-manifest/reader-invalid/file-is-directory.json",
      "v1/share-manifest/reader-invalid/game-both-played-and-skipped.json",
      "v1/share-manifest/reader-invalid/game-listed-twice.json",
      "v1/share-manifest/reader-invalid/games-unsorted.json",
      "v1/share-manifest/reader-invalid/instruction-sets-unsorted.json",
      "v1/share-manifest/reader-invalid/native-without-r-inv.json",
      "v1/share-manifest/reader-invalid/no-games-part.json",
      "v1/share-manifest/reader-invalid/pair-of-the-same-generation.json",
      "v1/share-manifest/reader-invalid/parts-unsorted.json",
      "v1/share-manifest/reader-invalid/path-parent-segment.json",
      "v1/share-manifest/reader-invalid/paths-differ-by-case.json",
      "v1/share-manifest/reader-invalid/shadow-difference-in-a-game-not-replayed.json",
      "v1/share-manifest/reader-invalid/shadow-game-both-replayed-and-not.json",
      "v1/share-manifest/reader-invalid/shadow-games-unsorted.json",
      "v1/share-manifest/reader-invalid/shadow-of-a-forfeited-game.json",
      "v1/share-manifest/reader-invalid/showdown-with-a-graph.json",
      "v1/share-order/reader-invalid/more-shares-than-games.json",
      "v1/share-order/reader-invalid/pair-of-the-same-generation.json",
      "v1/share-order/reader-invalid/shadow-game-outside-the-plan.json",
      "v1/share-order/reader-invalid/shadow-game-twice.json",
      "v1/share-order/reader-invalid/shadow-games-unsorted.json",
      "v1/team-dataset-manifest/reader-invalid/evaluation-only-near-over-draws.json",
      "v1/team-dataset-manifest/reader-invalid/merged-stratum-missing.json",
      "v1/team-dataset-manifest/reader-invalid/split-cell-is-a-member.json",
      "v1/team-dataset-manifest/reader-invalid/splits-out-of-order.json",
      "v1/team-dataset-manifest/reader-invalid/stratum-not-lowest-member.json",
      "v1/team-dataset-manifest/reader-invalid/teams-not-quota-sum.json",
      "v1/team-dataset-manifest/reader-invalid/unsorted-cells.json",
      "v1/team-generator-config/reader-invalid/components-unsorted.json",
      "v1/team-generator-config/reader-invalid/duplicate-item-weights.json",
      "v1/team-generator-config/reader-invalid/duplicate-kind.json",
      "v1/team-generator-config/reader-invalid/shares-not-1000.json",
      "v1/team-generator-config/reader-invalid/unknown-item.json",
      "v1/team-generator-config/reader-invalid/unsorted-item-weights.json",
      "v1/team-label-set/reader-invalid/default-is-a-value.json",
      "v1/team-label-set/reader-invalid/duplicate-label-ids.json",
      "v1/team-label-set/reader-invalid/duplicate-values.json",
      "v1/team-label-set/reader-invalid/unknown-engine-id.json",
      "v1/team-label-set/reader-invalid/unsorted-ids.json",
      "v1/team-record/reader-invalid/canonical-hash-mismatch.json",
      "v1/team-record/reader-invalid/duplicate-label-ids.json",
      "v1/team-record/reader-invalid/foreign-label-set.json",
      "v1/team-record/reader-invalid/labels-out-of-order.json",
      "v1/team-record/reader-invalid/paste-not-engine-export.json",
      "v1/team-record/reader-invalid/paste-unreproduced-line.json",
      "v1/team-record/reader-invalid/team-hash-mismatch.json",
      "v1/team-record/reader-invalid/value-not-in-label.json",
      "v1/team-snapshot-manifest/reader-invalid/cells-missing.json",
      "v1/team-snapshot-manifest/reader-invalid/cells-not-shard-sum.json",
      "v1/team-snapshot-manifest/reader-invalid/cells-out-of-order.json",
      "v1/team-snapshot-manifest/reader-invalid/duplicate-shard.json",
      "v1/team-snapshot-manifest/reader-invalid/object-path-differs.json",
      "v1/team-snapshot-manifest/reader-invalid/ranges-do-not-tile.json",
      "v1/team-snapshot-manifest/reader-invalid/ranges-out-of-order.json",
      "v1/team-snapshot-manifest/reader-invalid/rows-not-range-sum.json",
      "v1/team-snapshot-manifest/reader-invalid/shards-out-of-order.json",
      "v1/team-snapshot-manifest/reader-invalid/unsorted-dataset-hashes.json",
      "v1/team-snapshot-manifest/reader-invalid/wrong-logical-hash.json",
      "v1/team-vocabulary/reader-invalid/duplicate-moves.json",
      "v1/team-vocabulary/reader-invalid/foreign-ability.json",
      "v1/team-vocabulary/reader-invalid/min-over-max.json",
      "v1/team-vocabulary/reader-invalid/picked-over-max.json",
      "v1/team-vocabulary/reader-invalid/stale-engine-data-hash.json",
      "v1/team-vocabulary/reader-invalid/unknown-species.json",
      "v1/team-vocabulary/reader-invalid/unsorted-items.json",
      "v1/team-vocabulary/reader-invalid/unsorted-natures.json",
      "v1/team-vocabulary/reader-invalid/unsorted-roster.json",
      "v1/throughput-record/reader-invalid/breach-after-the-run.json",
      "v1/throughput-record/reader-invalid/forfeits-over-games.json",
      "v1/throughput-record/reader-invalid/gpu-used-differs-from-report.json",
      "v1/throughput-record/reader-invalid/rate-not-recomputed.json",
      "v1/throughput-record/reader-invalid/roles-unsorted.json",
      "v1/throughput-record/reader-invalid/stages-unsorted.json",
      "v1/throughput-record/reader-invalid/steady-rate-with-unknown-phase-cpu.json",
      "v1/throughput-record/reader-invalid/total-not-user-plus-system.json",
      "v1/throughput-record/reader-invalid/unsampled-not-remainder.json",
      "v1/throughput-record/reader-invalid/valid-contradicts-void-reasons.json",
      "v1/throughput-record/reader-invalid/void-reasons-not-implied.json",
      "v1/training-example/reader-invalid/choice-not-in-candidates.json",
      "v1/training-example/reader-invalid/features-2-array-under-1.json",
      "v1/training-example/reader-invalid/features-2-missing-array.json",
      "v1/training-example/reader-invalid/features-2-speeds-unsorted.json",
      "v1/training-example/reader-invalid/features-3-belief-under-2.json",
      "v1/training-example/reader-invalid/features-3-belief-unsorted.json",
      "v1/training-example/reader-invalid/features-outcome-history-unknown-under-2.json",
      "v1/training-example/reader-invalid/features-outcome-missing-array.json",
      "v1/training-example/reader-invalid/features-outcome-missing-switch-branch.json",
      "v1/training-example/reader-invalid/features-outcome-success-mismatch.json",
      "v1/training-example/reader-invalid/features-outcome-under-2.json",
      "v1/training-example/reader-invalid/features-outcome-unsorted.json",
      "v1/training-example/reader-invalid/features-unsorted.json",
      "v1/training-example/reader-invalid/opponent-sheet-other-wrong.json",
      "v1/training-example/reader-invalid/search-target-duplicate.json",
      "v1/training-example/reader-invalid/search-target-no-candidates.json",
      "v1/training-example/reader-invalid/search-target-out-of-range.json",
      "v1/training-example/reader-invalid/search-target-pending.json",
      "v1/training-example/reader-invalid/search-target-prior-short.json",
      "v1/training-example/reader-invalid/search-target-prior-zero.json",
      "v1/training-example/reader-invalid/search-target-unsorted.json",
      "v1/training-gate-rule/reader-invalid/alternative-below-null.json",
      "v1/training-gate-rule/reader-invalid/unsorted-claims.json",
      "v1/training-run-config/reader-invalid/anchor-no-warm-start.json",
      "v1/training-run-config/reader-invalid/anchor-threatened-features-1.json",
      "v1/training-run-config/reader-invalid/anchor-threatened-no-features.json",
      "v1/training-run-config/reader-invalid/anchor-zero-kl.json",
      "v1/training-run-config/reader-invalid/aux-move-head-no-term.json",
      "v1/training-run-config/reader-invalid/aux-moves-no-head.json",
      "v1/training-run-config/reader-invalid/aux-opponent-empty.json",
      "v1/training-run-config/reader-invalid/aux-opponent-heads-no-term.json",
      "v1/training-run-config/reader-invalid/aux-opponent-no-heads.json",
      "v1/training-run-config/reader-invalid/candidate-features-sheet-alone.json",
      "v1/training-run-config/reader-invalid/duplicate-baseline.json",
      "v1/training-run-config/reader-invalid/heads-do-not-divide-width.json",
      "v1/training-run-config/reader-invalid/imitation-no-warm-start.json",
      "v1/training-run-config/reader-invalid/inference-above-parallel.json",
      "v1/training-run-config/reader-invalid/inference-population.json",
      "v1/training-run-config/reader-invalid/inference-search-labels.json",
      "v1/training-run-config/reader-invalid/learner-cuda-graphs-cpu.json",
      "v1/training-run-config/reader-invalid/learner-cuda-graphs-population.json",
      "v1/training-run-config/reader-invalid/mirrored-passes-illusion.json",
      "v1/training-run-config/reader-invalid/mirrored-passes-played-target-kl.json",
      "v1/training-run-config/reader-invalid/mirrored-passes-shared-trunk.json",
      "v1/training-run-config/reader-invalid/mirrored-passes-threat-rows.json",
      "v1/training-run-config/reader-invalid/mirrored-passes-three-picks.json",
      "v1/training-run-config/reader-invalid/mirrored-passes-warm-start.json",
      "v1/training-run-config/reader-invalid/native-backend-probe-alone.json",
      "v1/training-run-config/reader-invalid/native-backend-probe-first.json",
      "v1/training-run-config/reader-invalid/native-backend-probe-without-features.json",
      "v1/training-run-config/reader-invalid/native-backend-provisional-format-2.json",
      "v1/training-run-config/reader-invalid/native-backend-two-battles.json",
      "v1/training-run-config/reader-invalid/picks-exceed-team.json",
      "v1/training-run-config/reader-invalid/play-temperature-default.json",
      "v1/training-run-config/reader-invalid/population-bound-excludes-start.json",
      "v1/training-run-config/reader-invalid/population-member-ppo-duplicate.json",
      "v1/training-run-config/reader-invalid/population-member-ppo-out-of-range.json",
      "v1/training-run-config/reader-invalid/population-member-ppo-unsorted.json",
      "v1/training-run-config/reader-invalid/population-override-outside-bound.json",
      "v1/training-run-config/reader-invalid/population-past-over-pool.json",
      "v1/training-run-config/reader-invalid/population-roots-exceed-members.json",
      "v1/training-run-config/reader-invalid/population-share-bound-excludes-start.json",
      "v1/training-run-config/reader-invalid/population-shares-sum.json",
      "v1/training-run-config/reader-invalid/population-target-kl-bound-unset.json",
      "v1/training-run-config/reader-invalid/population-warm-start-both.json",
      "v1/training-run-config/reader-invalid/potential-search-distill.json",
      "v1/training-run-config/reader-invalid/public-teams-no-dataset.json",
      "v1/training-run-config/reader-invalid/public-teams-population.json",
      "v1/training-run-config/reader-invalid/public-teams-search-labels.json",
      "v1/training-run-config/reader-invalid/public-teams-weights-repeated.json",
      "v1/training-run-config/reader-invalid/public-teams-weights-unsorted.json",
      "v1/training-run-config/reader-invalid/same-games-no-start.json",
      "v1/training-run-config/reader-invalid/search-distill-config-only.json",
      "v1/training-run-config/reader-invalid/search-distill-features-2.json",
      "v1/training-run-config/reader-invalid/search-distill-labels-only.json",
      "v1/training-run-config/reader-invalid/search-distill-no-team-dataset.json",
      "v1/training-run-config/reader-invalid/search-distill-no-value-warmup.json",
      "v1/training-run-config/reader-invalid/search-distill-no-warm-start.json",
      "v1/training-run-config/reader-invalid/search-distill-opponent-sheet.json",
      "v1/training-run-config/reader-invalid/search-distill-population.json",
      "v1/training-run-config/reader-invalid/search-distill-start-in-warmup.json",
      "v1/training-run-config/reader-invalid/shared-trunk-warm-start.json",
      "v1/training-run-config/reader-invalid/sheet-regimes-belief-source.json",
      "v1/training-run-config/reader-invalid/sheet-regimes-opponent-sheet.json",
      "v1/training-run-config/reader-invalid/sheet-regimes-population.json",
      "v1/training-run-config/reader-invalid/sheet-regimes-same-format.json",
      "v1/training-run-config/reader-invalid/start-from-population.json",
      "v1/training-run-config/reader-invalid/start-from-same-id.json",
      "v1/training-run-config/reader-invalid/start-from-warm-start.json",
      "v1/training-run-config/reader-invalid/value-warmup-no-warm-start.json",
      "v1/training-run-config/reader-invalid/warm-start-same-id.json",
      "v1/training-set/reader-invalid/duplicate-manifests.json",
      "v1/training-set/reader-invalid/learner-ready-no-policy.json",
      "v1/training-set/reader-invalid/routed-equals-primary.json",
      "v1/training-set/reader-invalid/routed-without-learner-ready.json",
      "v1/training-set/reader-invalid/search-labels-count-mismatch.json",
      "v1/training-set/reader-invalid/search-labels-duplicate-reason.json",
      "v1/training-set/reader-invalid/search-labels-unsorted.json",
      "v1/training-set/reader-invalid/unsorted-episodes.json",
      "v1/usage-prior/reader-invalid/abilities-sum.json",
      "v1/usage-prior/reader-invalid/duplicate-item.json",
      "v1/usage-prior/reader-invalid/empty-slots-over.json",
      "v1/usage-prior/reader-invalid/fallback-unknown-species.json",
      "v1/usage-prior/reader-invalid/fallback-unsorted.json",
      "v1/usage-prior/reader-invalid/forme-weights-sum.json",
      "v1/usage-prior/reader-invalid/inclusion-over-denominator.json",
      "v1/usage-prior/reader-invalid/items-sum.json",
      "v1/usage-prior/reader-invalid/moves-denominator.json",
      "v1/usage-prior/reader-invalid/moves-sum.json",
      "v1/usage-prior/reader-invalid/other-engine-data.json",
      "v1/usage-prior/reader-invalid/other-format.json",
      "v1/usage-prior/reader-invalid/spread-over-limit.json",
      "v1/usage-prior/reader-invalid/spreads-sum.json",
      "v1/usage-prior/reader-invalid/stale-vocabulary-hash.json",
      "v1/usage-prior/reader-invalid/too-many-items.json",
      "v1/usage-prior/reader-invalid/too-many-moves.json",
      "v1/usage-prior/reader-invalid/too-many-spreads.json",
      "v1/usage-prior/reader-invalid/unknown-ability.json",
      "v1/usage-prior/reader-invalid/unknown-forme.json",
      "v1/usage-prior/reader-invalid/unknown-item.json",
      "v1/usage-prior/reader-invalid/unknown-move.json",
      "v1/usage-prior/reader-invalid/unknown-nature.json",
      "v1/usage-prior/reader-invalid/unknown-species.json",
      "v1/usage-prior/reader-invalid/unsorted-inputs.json",
      "v1/usage-prior/reader-invalid/unsorted-moves.json",
      "v1/usage-prior/reader-invalid/unsorted-species.json",
      "v1/usage-prior/reader-invalid/unsorted-spreads.json",
      "v1/usage-weight-table/reader-invalid/abilities-sum.json",
      "v1/usage-weight-table/reader-invalid/duplicate-item.json",
      "v1/usage-weight-table/reader-invalid/items-sum.json",
      "v1/usage-weight-table/reader-invalid/moves-sum.json",
      "v1/usage-weight-table/reader-invalid/other-engine-data.json",
      "v1/usage-weight-table/reader-invalid/other-format.json",
      "v1/usage-weight-table/reader-invalid/species-root.json",
      "v1/usage-weight-table/reader-invalid/species-sum.json",
      "v1/usage-weight-table/reader-invalid/spread-over-limit.json",
      "v1/usage-weight-table/reader-invalid/spreads-sum.json",
      "v1/usage-weight-table/reader-invalid/stale-vocabulary-hash.json",
      "v1/usage-weight-table/reader-invalid/teammate-root.json",
      "v1/usage-weight-table/reader-invalid/teammates-sum.json",
      "v1/usage-weight-table/reader-invalid/too-many-items.json",
      "v1/usage-weight-table/reader-invalid/too-many-moves.json",
      "v1/usage-weight-table/reader-invalid/too-many-spreads.json",
      "v1/usage-weight-table/reader-invalid/too-many-teammates.json",
      "v1/usage-weight-table/reader-invalid/unknown-ability.json",
      "v1/usage-weight-table/reader-invalid/unknown-item.json",
      "v1/usage-weight-table/reader-invalid/unknown-move.json",
      "v1/usage-weight-table/reader-invalid/unknown-nature.json",
      "v1/usage-weight-table/reader-invalid/unknown-species.json",
      "v1/usage-weight-table/reader-invalid/unknown-teammate.json",
      "v1/usage-weight-table/reader-invalid/unsorted-moves.json",
      "v1/usage-weight-table/reader-invalid/unsorted-sources.json",
      "v1/usage-weight-table/reader-invalid/unsorted-species.json",
      "v1/usage-weight-table/reader-invalid/unsorted-spreads.json",
      "v1/usage-weight-table/reader-invalid/unsorted-teammates.json",
      "v1/world-writers/reader-invalid/admitted-class.json",
      "v1/world-writers/reader-invalid/admitted-confusion.json",
      "v1/world-writers/reader-invalid/admitted-refusal-id.json",
      "v1/world-writers/reader-invalid/admitted-unknown-id.json",
      "v1/world-writers/reader-invalid/bad-line-kind.json",
      "v1/world-writers/reader-invalid/class-not-offered.json",
      "v1/world-writers/reader-invalid/condition-on-wrong-item.json",
      "v1/world-writers/reader-invalid/duplicate-admitted.json",
      "v1/world-writers/reader-invalid/id-under-two-rows.json",
      "v1/world-writers/reader-invalid/missing-item.json",
      "v1/world-writers/reader-invalid/unknown-condition.json",
      "v1/world-writers/reader-invalid/unknown-engine-id.json",
      "v1/world-writers/reader-invalid/unsorted-admitted.json",
      "v1/world-writers/reader-invalid/unsorted-ids.json",
      "v1/world-writers/reader-invalid/unsorted-items.json",
    ]);
  });

  // ADR-009 section 4: the manifests' readers refuse what the profile cannot say.
  it.each([
    ["v1/evaluation-run-manifest/reader-invalid/unsorted.json", readEvaluationRunManifest, "sorted and unique"],
    ["v1/evaluation-run-manifest/reader-invalid/duplicate.json", readEvaluationRunManifest, "sorted and unique"],
    ["v1/training-set/reader-invalid/unsorted-episodes.json", readTrainingSet, "episode_hashes must be sorted and unique"],
    ["v1/training-example/reader-invalid/choice-not-in-candidates.json", readTrainingExample, "is not among its"],
    ["v1/training-example/reader-invalid/features-unsorted.json", readTrainingExample, "sorted and unique"],
    ["v1/training-example/reader-invalid/features-2-array-under-1.json", readTrainingExample, "present exactly under probe-damage/2"],
    ["v1/training-example/reader-invalid/features-2-missing-array.json", readTrainingExample, "present exactly under probe-damage/2"],
    ["v1/training-example/reader-invalid/features-2-speeds-unsorted.json", readTrainingExample, "speeds must be sorted and unique"],
    ["v1/training-example/reader-invalid/features-3-belief-under-2.json", readTrainingExample, "present exactly under probe-damage/2"],
    ["v1/training-example/reader-invalid/features-3-belief-unsorted.json", readTrainingExample, "belief_threats must be sorted and unique"],
    ["v1/training-example/reader-invalid/features-outcome-under-2.json", readTrainingExample, "present exactly under probe-damage/2"],
    ["v1/training-example/reader-invalid/features-outcome-missing-array.json", readTrainingExample, "present exactly under probe-damage/2"],
    ["v1/training-example/reader-invalid/features-outcome-unsorted.json", readTrainingExample, "outcomes must be sorted and unique"],
    ["v1/training-example/reader-invalid/features-outcome-missing-switch-branch.json", readTrainingExample, "outcomes: each own move part starts with its switch branch"],
    ["v1/training-example/reader-invalid/features-outcome-success-mismatch.json", readTrainingExample, "success_ppm must be floor"],
    ["v1/training-example/reader-invalid/features-outcome-history-unknown-under-2.json", readTrainingExample, "history_unknown is a probe-outcome/1 value"],
    ["v1/training-example/reader-invalid/search-target-duplicate.json", readTrainingExample, "ascending by candidate index and unique"],
    ["v1/training-example/reader-invalid/search-target-unsorted.json", readTrainingExample, "ascending by candidate index and unique"],
    ["v1/training-example/reader-invalid/search-target-no-candidates.json", readTrainingExample, "needs the example's candidates"],
    ["v1/training-example/reader-invalid/search-target-out-of-range.json", readTrainingExample, "a candidate the example does not have"],
    ["v1/training-example/reader-invalid/search-target-pending.json", readTrainingExample, "names a pending candidate"],
    ["v1/training-example/reader-invalid/search-target-prior-short.json", readTrainingExample, "one entry per candidate"],
    ["v1/training-example/reader-invalid/search-target-prior-zero.json", readTrainingExample, "must sum to at least 1"],
    ["v1/training-set/reader-invalid/search-labels-count-mismatch.json", readTrainingSet, "labelled must equal its examples"],
    ["v1/training-set/reader-invalid/search-labels-duplicate-reason.json", readTrainingSet, "sorted by reason and unique"],
    ["v1/training-set/reader-invalid/search-labels-unsorted.json", readTrainingSet, "sorted by reason and unique"],
    ["v1/training-set/reader-invalid/learner-ready-no-policy.json", readTrainingSet, "must name its behaviour_policy_id"],
    ["v1/training-set/reader-invalid/routed-equals-primary.json", readTrainingSet, "routed_behaviour_policy_id must differ"],
    ["v1/training-set/reader-invalid/routed-without-learner-ready.json", readTrainingSet, "routed_behaviour_policy_id needs learner_ready"],
    ["v1/training-set/reader-invalid/duplicate-manifests.json", readTrainingSet, "evaluation_manifest_hashes must be sorted and unique"],
  ])("the reader refuses %s", (file, reader, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => reader(committed(file))).toThrow(TrainingLoaderError);
    expect(() => reader(committed(file))).toThrow(message);
  });

  // ADR-026 section 5: the SearchConfig reader refuses what the profile cannot say.
  it.each([
    ["v1/search-config/reader-invalid/inexact-uniform-share.json", readSearchConfig, "exact millionths"],
    ["v1/search-config/reader-invalid/min-worlds-over-n.json", readSearchConfig, "exceeds the worlds"],
    ["v1/search-config/reader-invalid/no-uniform-without-full-weight.json", readSearchConfig, "whole weight"],
    ["v1/search-config/reader-invalid/slot-cover-without-k-max.json", readSearchConfig, "k_max is present exactly"],
    ["v1/search-config/reader-invalid/k-max-without-slot-cover.json", readSearchConfig, "k_max is present exactly"],
    ["v1/search-config/reader-invalid/slot-cover-top-k-differs.json", readSearchConfig, "top_k equals k_max"],
  ])("the search config reader refuses %s", (file, reader, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => reader(committed(file))).toThrow(SearchConfigError);
    expect(() => reader(committed(file))).toThrow(message);
  });

  // ADR-029 section 4: the PreviewSolveConfig reader refuses what the profile cannot say.
  it.each([
    ["v1/preview-solve-config/reader-invalid/min-valid-over-n.json", "min_valid exceeds"],
    ["v1/preview-solve-config/reader-invalid/iterative-without-iterations.json", "iterations is present exactly"],
    ["v1/preview-solve-config/reader-invalid/exact-support-with-iterations.json", "iterations is present exactly"],
  ])("the preview solve config reader refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readPreviewSolveConfig(committed(file))).toThrow(PreviewSolveConfigError);
    expect(() => readPreviewSolveConfig(committed(file))).toThrow(message);
  });

  // ADR-010 section 5: the TrainingRunConfig reader refuses what the profile cannot say.
  it.each([
    ["v1/training-run-config/reader-invalid/heads-do-not-divide-width.json", "must be a multiple of n_heads"],
    ["v1/training-run-config/reader-invalid/picks-exceed-team.json", "cannot exceed max_team"],
    ["v1/training-run-config/reader-invalid/duplicate-baseline.json", "may be listed once"],
    ["v1/training-run-config/reader-invalid/same-games-no-start.json", "seeds.games_key needs start_from"],
    ["v1/training-run-config/reader-invalid/start-from-population.json", "start_from: cannot be combined with a population"],
    ["v1/training-run-config/reader-invalid/start-from-same-id.json", "start_from: names one checkpoint for both roles"],
    ["v1/training-run-config/reader-invalid/start-from-warm-start.json", "start_from: cannot be combined with warm_start"],
    ["v1/training-run-config/reader-invalid/warm-start-same-id.json", "one checkpoint for both roles"],
    ["v1/training-run-config/reader-invalid/value-warmup-no-warm-start.json", "needs warm_start"],
    ["v1/training-run-config/reader-invalid/anchor-no-warm-start.json", "ppo.anchor needs warm_start"],
    ["v1/training-run-config/reader-invalid/anchor-threatened-features-1.json", "needs candidate_features of probe-damage/2 or probe-outcome/1"],
    ["v1/training-run-config/reader-invalid/anchor-threatened-no-features.json", "needs candidate_features of probe-damage/2 or probe-outcome/1"],
    ["v1/training-run-config/reader-invalid/anchor-zero-kl.json", "needs ppo.anchor.threatened"],
    ["v1/training-run-config/reader-invalid/play-temperature-default.json", "is the default"],
    ["v1/training-run-config/reader-invalid/inference-above-parallel.json", "cannot exceed generation.n_parallel"],
    ["v1/training-run-config/reader-invalid/inference-population.json", "cannot be combined with a population"],
    ["v1/training-run-config/reader-invalid/inference-search-labels.json", "cannot be combined with generation.search_labels"],
    ["v1/training-run-config/reader-invalid/learner-cuda-graphs-cpu.json", "learner.cuda_graphs needs learner.device cuda"],
    ["v1/training-run-config/reader-invalid/learner-cuda-graphs-population.json", "learner.cuda_graphs cannot be combined with a population"],
    ["v1/training-run-config/reader-invalid/mirrored-passes-warm-start.json", "cannot be combined with warm_start"],
    ["v1/training-run-config/reader-invalid/mirrored-passes-shared-trunk.json", "combined with model.options.shared_trunk"],
    ["v1/training-run-config/reader-invalid/mirrored-passes-threat-rows.json", "candidate feature set probe-damage/2"],
    ["v1/training-run-config/reader-invalid/mirrored-passes-illusion.json", "needs Illusion in generation.excluded_abilities"],
    ["v1/training-run-config/reader-invalid/mirrored-passes-three-picks.json", "needs max_picks 4"],
    ["v1/training-run-config/reader-invalid/mirrored-passes-played-target-kl.json", "target_kl_micro when old_probability is played"],
    ["v1/training-run-config/reader-invalid/shared-trunk-warm-start.json", "shared_trunk cannot be combined"],
    ["v1/training-run-config/reader-invalid/native-backend-provisional-format-2.json", "needs experiment_arm"],
    ["v1/training-run-config/reader-invalid/candidate-features-sheet-alone.json", "needs the opponent_sheet encoder option"],
    ["v1/training-run-config/reader-invalid/native-backend-probe-without-features.json", "needs the candidate_features encoder option"],
    ["v1/training-run-config/reader-invalid/native-backend-probe-alone.json", "battle-native entry comes first"],
    ["v1/training-run-config/reader-invalid/native-backend-probe-first.json", "battle-native entry comes first"],
    ["v1/training-run-config/reader-invalid/native-backend-two-battles.json", "one probe-native entry may follow it"],
    ["v1/training-run-config/reader-invalid/public-teams-no-dataset.json", "public_teams: needs a team_dataset"],
    ["v1/training-run-config/reader-invalid/public-teams-population.json", "public_teams: cannot be combined with a population"],
    ["v1/training-run-config/reader-invalid/public-teams-search-labels.json", "public_teams: cannot be combined with generation.search_labels"],
    ["v1/training-run-config/reader-invalid/public-teams-weights-repeated.json", "sorted by source_id and unique"],
    ["v1/training-run-config/reader-invalid/public-teams-weights-unsorted.json", "sorted by source_id and unique"],
    ["v1/training-run-config/reader-invalid/sheet-regimes-same-format.json", "open_format must be another format than format_id"],
    ["v1/training-run-config/reader-invalid/sheet-regimes-belief-source.json", "closed_sheet_source belief is accepted once"],
    ["v1/training-run-config/reader-invalid/sheet-regimes-population.json", "cannot be combined with a population"],
    ["v1/training-run-config/reader-invalid/sheet-regimes-opponent-sheet.json", "cannot be combined with the opponent_sheet encoder option"],
    ["v1/training-run-config/reader-invalid/search-distill-labels-only.json", "come together or not at all"],
    ["v1/training-run-config/reader-invalid/search-distill-config-only.json", "come together or not at all"],
    ["v1/training-run-config/reader-invalid/search-distill-population.json", "cannot be combined with a population"],
    ["v1/training-run-config/reader-invalid/search-distill-no-warm-start.json", "search distillation needs warm_start"],
    ["v1/training-run-config/reader-invalid/potential-search-distill.json", "cannot be combined with ppo.search_distill"],
    ["v1/training-run-config/reader-invalid/search-distill-no-value-warmup.json", "needs ppo.value_warmup"],
    ["v1/training-run-config/reader-invalid/search-distill-start-in-warmup.json", "start_generation must be at least"],
    ["v1/training-run-config/reader-invalid/search-distill-opponent-sheet.json", "opponent_sheet encoder option"],
    ["v1/training-run-config/reader-invalid/search-distill-features-2.json", "probe-damage/2: its value reads candidate rows"],
    ["v1/training-run-config/reader-invalid/search-distill-no-team-dataset.json", "needs a team_dataset"],
    ["v1/training-run-config/reader-invalid/population-bound-excludes-start.json", "explore.bounds.learning_rate_micro must contain"],
    ["v1/training-run-config/reader-invalid/population-member-ppo-duplicate.json", "sorted by member and unique"],
    ["v1/training-run-config/reader-invalid/population-member-ppo-out-of-range.json", "at or above members"],
    ["v1/training-run-config/reader-invalid/population-member-ppo-unsorted.json", "sorted by member and unique"],
    ["v1/training-run-config/reader-invalid/population-override-outside-bound.json", "explore.bounds.epochs must contain"],
    ["v1/training-run-config/reader-invalid/population-past-over-pool.json", "cannot exceed past_pool.max_size"],
    ["v1/training-run-config/reader-invalid/population-roots-exceed-members.json", "min_roots cannot exceed members"],
    ["v1/training-run-config/reader-invalid/population-share-bound-excludes-start.json", "explore.bounds.ladder_ppm must contain"],
    ["v1/training-run-config/reader-invalid/population-shares-sum.json", "must sum to 1000000"],
    ["v1/training-run-config/reader-invalid/population-warm-start-both.json", "would give every member the same pair"],
    ["v1/training-run-config/reader-invalid/population-target-kl-bound-unset.json", "needs ppo.target_kl_micro"],
  ])("readTrainingRunConfig refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readTrainingRunConfig(committed(file))).toThrow(TrainingRunConfigError);
    expect(() => readTrainingRunConfig(committed(file))).toThrow(message);
  });

  // ADR-019 track 1: the CloneRunConfig reader refuses what the profile cannot say.
  it.each([
    ["v1/clone-run-config/reader-invalid/heads-do-not-divide-width.json", "must be a multiple of n_heads"],
    ["v1/clone-run-config/reader-invalid/picks-exceed-team.json", "cannot exceed max_team"],
    ["v1/clone-run-config/reader-invalid/situation-weights-no-recent-history.json", "needs model.encoder.options.recent_history"],
    ["v1/clone-run-config/reader-invalid/situation-weights-no-threat-rows.json", "needs candidate_features of probe-damage/2 or probe-outcome/1"],
  ])("readCloneRunConfig refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readCloneRunConfig(committed(file))).toThrow(CloneRunConfigError);
    expect(() => readCloneRunConfig(committed(file))).toThrow(message);
  });

  // ADR-009 section 3: the LeagueRunRecord reader refuses what the profile cannot say.
  it.each([
    ["v1/league-run-record/reader-invalid/counts-disagree.json", "played + forfeits must equal games"],
    ["v1/league-run-record/reader-invalid/episodes-not-two-per-game.json", "two per played game"],
    ["v1/league-run-record/reader-invalid/unsorted-opponents.json", "sorted by opponent_policy_id"],
    ["v1/league-run-record/reader-invalid/duplicate-opponent.json", "sorted by opponent_policy_id"],
    ["v1/league-run-record/reader-invalid/opponents-do-not-sum.json", "must sum to games"],
    ["v1/league-run-record/reader-invalid/regimes-do-not-sum.json", "the regimes' counts must sum to games"],
    ["v1/league-run-record/reader-invalid/regimes-without-manifests.json", "come together or not at all"],
    ["v1/league-run-record/reader-invalid/manifests-unsorted.json", "game_manifests must be sorted by their JCS bytes"],
  ])("readLeagueRunRecord refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readLeagueRunRecord(committed(file))).toThrow(LeagueRunRecordError);
    expect(() => readLeagueRunRecord(committed(file))).toThrow(message);
  });

  // ADR-021 section 8: the LeagueRunRecord version 2 reader refuses what the profile cannot say.
  it.each([
    ["duplicate-member", "members must be sorted"],
    ["member-baseline-decisions-exceed", "cannot exceed its decisions"],
    ["member-baseline-games-disagree", "games must equal"],
    ["member-baseline-not-an-opponent", "games must equal"],
    ["member-baseline-probe-runs-exceed-queries", "cannot exceed its queries"],
    ["member-baselines-unsorted", "baselines must be sorted"],
    ["member-causes-do-not-sum", "must sum to forfeits"],
    ["member-causes-missing", "must be present with forfeits"],
    ["member-causes-unsorted", "forfeit_causes must be sorted by cause"],
    ["member-causes-without-forfeits", "must be absent without forfeits"],
    ["member-counts-disagree", "played + forfeits must equal games"],
    ["member-duplicate-opponent", "opponents must be sorted"],
    ["member-episodes-disagree", "played self-play games"],
    ["member-episodes-ignore-self-play", "played self-play games"],
    ["member-opponents-games-do-not-sum", "games must sum to its games"],
    ["member-opponents-played-do-not-sum", "played counts must sum"],
    ["member-opponents-unsorted", "opponents must be sorted"],
    ["members-unsorted", "members must be sorted"],
    ["members-unsorted-numeric", "members must be sorted"],
    ["opponent-member-unknown", "names a member the record does not hold"],
    ["opponent-played-exceeds-games", "played cannot exceed its games"],
    ["opponent-policy-is-not-the-members", "pair_policy_id"],
    ["self-entry-wrong-policy", "pair_policy_id"],
    ["symmetry-games-differ", "about each other must agree"],
    ["symmetry-missing", "about each other must agree"],
    ["symmetry-played-differ", "about each other must agree"],
    ["total-cause-above-members-sum", "between the largest member count"],
    ["total-cause-not-a-members", "between the largest member count"],
    ["total-causes-do-not-sum", "the record's forfeit causes' counts must sum"],
    ["total-causes-missing", "the record's forfeit_causes must be present"],
    ["total-causes-without-forfeits", "the record's forfeit_causes must be absent"],
    ["total-counts-disagree", "the record's played + forfeits"],
    ["total-episodes-differs", "the record's episodes"],
    ["total-games-differs", "count distinct games"],
    ["total-games-is-the-members-sum", "count distinct games"],
    ["total-played-differs", "count distinct games"],
  ])("readLeagueRunRecordV2 refuses %s", (name, message) => {
    const file = `v1/league-run-record-2/reader-invalid/${name}.json`;
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readLeagueRunRecordV2(committed(file))).toThrow(LeagueRunRecordError);
    expect(() => readLeagueRunRecordV2(committed(file))).toThrow(message);
  });

  // ADR-010 section 2: the worker protocol's readers refuse what the profile cannot say.
  it.each([
    ["v1/policy-query/reader-invalid/identity-differs.json", readPolicyQuery, "identity differs from its observation"],
    ["v1/policy-query/reader-invalid/temperature-explicit-default.json", readPolicyQuery, "must be omitted"],
    ["v1/policy-query/reader-invalid/duplicate-candidate.json", readPolicyQuery, "is listed twice"],
    ["v1/policy-query/reader-invalid/no-candidates.json", readPolicyQuery, "only a value query"],
    ["v1/policy-query/reader-invalid/value-with-candidates.json", readPolicyQuery, "carries no candidates"],
    ["v1/policy-query/reader-invalid/value-with-features.json", readPolicyQuery, "no candidate_features"],
    ["v1/policy-query/reader-invalid/value-with-sheet.json", readPolicyQuery, "no candidate_features"],
    ["v1/policy-query/reader-invalid/evaluate-duplicate-candidate.json", readPolicyQuery, "is listed twice"],
    ["v1/policy-query/reader-invalid/features-unsorted.json", readPolicyQuery, "sorted and unique"],
    ["v1/policy-query/reader-invalid/features-duplicate-row.json", readPolicyQuery, "sorted and unique"],
    ["v1/policy-query/reader-invalid/features-2-array-under-1.json", readPolicyQuery, "present exactly under probe-damage/2"],
    ["v1/policy-query/reader-invalid/features-2-missing-array.json", readPolicyQuery, "present exactly under probe-damage/2"],
    ["v1/policy-query/reader-invalid/features-2-threats-unsorted.json", readPolicyQuery, "threats must be sorted and unique"],
    ["v1/policy-query/reader-invalid/features-2-speeds-duplicate.json", readPolicyQuery, "speeds must be sorted and unique"],
    ["v1/policy-query/reader-invalid/features-2-priorities-unsorted.json", readPolicyQuery, "own_priorities must be sorted and unique"],
    ["v1/policy-query/reader-invalid/features-2-foe-priorities-unsorted.json", readPolicyQuery, "foe_priorities must be sorted and unique"],
    ["v1/policy-query/reader-invalid/features-3-missing-belief-threats.json", readPolicyQuery, "present exactly under probe-damage/2"],
    ["v1/policy-query/reader-invalid/features-3-belief-under-2.json", readPolicyQuery, "present exactly under probe-damage/2"],
    ["v1/policy-query/reader-invalid/features-3-refused-with-rows.json", readPolicyQuery, "belief_threats_refused"],
    ["v1/policy-query/reader-invalid/features-3-refused-under-2.json", readPolicyQuery, "belief_threats_refused"],
    ["v1/policy-query/reader-invalid/features-3-belief-unsorted.json", readPolicyQuery, "belief_threats must be sorted and unique"],
    ["v1/policy-query/reader-invalid/features-3-belief-repeats-revealed.json", readPolicyQuery, "repeats a move already in threats"],
    ["v1/policy-query/reader-invalid/features-outcome-under-2.json", readPolicyQuery, "present exactly under probe-damage/2"],
    ["v1/policy-query/reader-invalid/features-outcome-missing-array.json", readPolicyQuery, "with outcomes under probe-outcome/1"],
    ["v1/policy-query/reader-invalid/features-outcome-missing-speeds.json", readPolicyQuery, "present exactly under probe-damage/2"],
    ["v1/policy-query/reader-invalid/features-outcome-unsorted.json", readPolicyQuery, "outcomes must be sorted and unique"],
    ["v1/policy-query/reader-invalid/features-outcome-duplicate.json", readPolicyQuery, "outcomes must be sorted and unique"],
    ["v1/policy-query/reader-invalid/features-outcome-missing-switch-branch.json", readPolicyQuery, "outcomes: each own move part starts with its switch branch"],
    ["v1/policy-query/reader-invalid/features-outcome-missing-move-branch.json", readPolicyQuery, "outcomes: each own move part has a switch branch and one to 4 move branches"],
    ["v1/policy-query/reader-invalid/features-outcome-assumed-with-revealed.json", readPolicyQuery, "an assumed branch is the only move branch"],
    ["v1/policy-query/reader-invalid/features-outcome-switch-with-foe-move.json", readPolicyQuery, "a switch branch has no foe move"],
    ["v1/policy-query/reader-invalid/features-outcome-success-mismatch.json", readPolicyQuery, "success_ppm must be floor"],
    ["v1/policy-query/reader-invalid/features-outcome-precondition-mismatch.json", readPolicyQuery, "the precondition does not fit its ppm"],
    ["v1/policy-query/reader-invalid/features-outcome-history-unknown-under-2.json", readPolicyQuery, "history_unknown is a probe-outcome/1 value"],
    ["v1/policy-handshake/reader-invalid/unsorted-contracts.json", readHandshake, "sorted by name"],
    ["v1/policy-handshake/reader-invalid/duplicate-contracts.json", readHandshake, "sorted by name"],
    ["v1/policy-handshake/reader-invalid/unsorted-checkpoints.json", readHandshake, "sorted by role"],
  ])("the policy reader refuses %s", (file, reader, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => reader(committed(file))).toThrow(PolicyProtocolError);
    expect(() => reader(committed(file))).toThrow(message);
  });

  // ADR-027 section 2: the opponent_sheet reader rules, on the standalone block and inside a query and an example.
  it.each([
    ["v1/opponent-sheet/reader-invalid/unsorted-entries.json", "sorted by ppm descending then id, and unique"],
    ["v1/opponent-sheet/reader-invalid/duplicate-entry.json", "sorted by ppm descending then id, and unique"],
    ["v1/opponent-sheet/reader-invalid/other-ppm-wrong.json", "other_ppm must be max(0, 1000000"],
    ["v1/opponent-sheet/reader-invalid/revealed-two-entries.json", "a revealed field holds its one value"],
    ["v1/opponent-sheet/reader-invalid/unknown-with-entries.json", "source unknown has no entries"],
    ["v1/opponent-sheet/reader-invalid/belief-sheet-source.json", "a belief block has no field of source sheet"],
    ["v1/opponent-sheet/reader-invalid/refusal-not-unknown.json", "brought_ppm does not fit brought_source"],
    ["v1/opponent-sheet/reader-invalid/refusal-on-sheet.json", "only a belief block can carry a refusal"],
    ["v1/opponent-sheet/reader-invalid/engine-sheet-predicted-field.json", "holds every item, ability, nature and move field at source sheet"],
    ["v1/opponent-sheet/reader-invalid/revealed-only-predicted.json", "revealed or unknown fields only"],
    ["v1/opponent-sheet/reader-invalid/slots-known-over-certain.json", "slots_known counts revealed moves"],
    ["v1/opponent-sheet/reader-invalid/brought-unknown-nonzero.json", "brought_ppm does not fit brought_source"],
  ])("readOpponentSheet refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readOpponentSheet(committed(file))).toThrow(OpponentSheetError);
    expect(() => readOpponentSheet(committed(file))).toThrow(message);
  });

  it("readOpponentSheet accepts the valid samples and refuses the invalid ones", () => {
    for (const name of ["belief", "refused", "revealed-only", "engine-sheet", "oracle-diagnostic"]) expect(readOpponentSheet(committed(`v1/opponent-sheet/valid/${name}.json`)).slots).toHaveLength(6);
    for (const file of Object.keys(fresh).filter((f) => f.startsWith("v1/opponent-sheet/invalid/"))) expect(() => readOpponentSheet(committed(file)), file).toThrow(OpponentSheetError);
  });

  it("the query and the example readers apply the same rules to the block they carry", () => {
    expect(readPolicyQuery(committed("v1/policy-query/valid/battle-opponent-sheet.json")).opponent_sheet?.source.kind).toBe("belief");
    expect(readPolicyQuery(committed("v1/policy-query/valid/battle-opponent-sheet-oracle.json")).opponent_sheet?.source.kind).toBe("oracle-diagnostic");
    expect(readTrainingExample(committed("v1/training-example/valid/battle-opponent-sheet.json")).opponent_sheet?.source.kind).toBe("belief");
    const bad = "v1/policy-query/reader-invalid/opponent-sheet-unsorted.json";
    expect(() => readPolicyQuery(committed(bad))).toThrow(PolicyProtocolError);
    expect(() => readPolicyQuery(committed(bad))).toThrow("opponent_sheet: slot 0 item: the entries must be sorted");
    const example = "v1/training-example/reader-invalid/opponent-sheet-other-wrong.json";
    expect(() => readTrainingExample(committed(example))).toThrow(TrainingLoaderError);
    expect(() => readTrainingExample(committed(example))).toThrow("opponent_sheet: slot 0 item: other_ppm must be");
  });

  it("the policy readers accept the valid samples, and the hello lists this side's contracts", () => {
    for (const name of ["battle", "preview", "battle-a2", "battle-evaluate", "preview-evaluate", "battle-features-evaluate"]) expect(readPolicyQuery(committed(`v1/policy-query/valid/${name}.json`)).schema_version).toBe(1);
    for (const name of ["recommendation", "unsupported-candidate", "invalid-query"]) {
      expect(readPolicyReply(committed(`v1/policy-reply/valid/${name}.json`)).query_id).toBe(1);
    }
    for (const name of ["evaluation", "value-out-of-unit", "invalid-query"]) {
      expect(readEvaluationReply(committed(`v1/evaluation-reply/valid/${name}.json`)).query_id).toBe(1);
    }
    expect(() => readEvaluationReply({})).toThrow(PolicyProtocolError);
    expect(readHandshake(committed("v1/policy-handshake/valid/hello.json")).message.contracts).toEqual(contractVersions());
    expect(readHandshake(committed("v1/policy-handshake/valid/ready.json")).message.kind).toBe("ready");
    expect(() => readPolicyReply({})).toThrow(PolicyProtocolError);
  });

  // ADR-010 section 3: the engine-data reader refuses what the profile cannot say.
  it.each([
    ["v1/engine-data/reader-invalid/unsorted-species.json", /species: .* repeated or out of order/],
    ["v1/engine-data/reader-invalid/duplicate-species.json", /species: .* repeated or out of order/],
    ["v1/engine-data/reader-invalid/dangling-type.json", /unknown type/],
    ["v1/engine-data/reader-invalid/short-damage-row.json", /damage_taken is not one entry per type/],
  ])("readEngineData refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readEngineData(committed(file))).toThrow(EngineDataError);
    expect(() => readEngineData(committed(file))).toThrow(message);
  });

  it.each([
    ["v1/engine-data-2/reader-invalid/unsorted-conditions.json", /conditions: .* repeated or out of order/],
    ["v1/engine-data-2/reader-invalid/duplicate-condition.json", /conditions: .* repeated or out of order/],
  ])("readEngineDataV2 refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readEngineDataV2(committed(file))).toThrow(EngineDataError);
    expect(() => readEngineDataV2(committed(file))).toThrow(message);
  });

  it("holds a valid engine-data sample the reader accepts", () => {
    expect(readEngineData(committed("v1/engine-data/valid/golden.json")).species).toHaveLength(2);
  });

  // ADR-013 section 4: the team readers refuse what the profile cannot compute or compare.
  describe("the team records", () => {
    const table = exportEngineData(loadSampleEngine(), SAMPLE_FORMAT);
    const slimTable = (): ReturnType<typeof exportEngineData> => {
      const vocabulary = committed("v1/team-vocabulary/valid/golden.json") as { roster: { id: string; moves: string[] }[]; items: string[] };
      const species = new Set(vocabulary.roster.map((r) => r.id));
      const moves = new Set(vocabulary.roster.flatMap((r) => r.moves));
      const kept = table.species.filter((s) => species.has(s.id));
      const abilities = new Set(kept.flatMap((s) => s.abilities));
      return {
        ...table,
        species: kept,
        moves: table.moves.filter((m) => moves.has(m.id)),
        items: table.items.filter((i) => vocabulary.items.includes(i.id)),
        abilities: table.abilities.filter((a) => abilities.has(a.id)),
      };
    };
    const engine = loadSampleEngine();
    const labelSet = (): ReturnType<typeof readTeamLabelSet> => readTeamLabelSet(committed("v1/team-label-set/valid/golden.json"));

    it("accepts every valid sample", () => {
      expect(readTeamVocabulary(committed("v1/team-vocabulary/valid/golden.json"), slimTable()).roster).toHaveLength(2);
      expect(readTeamRecord(engine, committed("v1/team-record/valid/golden.json"), labelSet()).origin.split).toBe("dev");
      expect(readTeamLabelSet(committed("v1/team-label-set/valid/golden.json"), table).labels).toHaveLength(3);
      expect(readTeamGeneratorConfig(committed("v1/team-generator-config/valid/golden.json"), table).iv).toBe(31);
      expect(readTeamDatasetManifest(committed("v1/team-dataset-manifest/valid/golden.json")).splits).toHaveLength(2);
      expect(readTeamDatasetManifest(committed("v1/team-dataset-manifest/valid/merged.json")).merged_cells).toHaveLength(1);
      for (const name of ["first", "extended"]) expect(readTeamSnapshotManifest(committed(`v1/team-snapshot-manifest/valid/${name}.json`)).shards.length).toBeGreaterThan(0);
    });

    it.each([
      ["unsorted-roster", /roster: .* repeated or out of order/],
      ["duplicate-moves", /moves: .* repeated or out of order/],
      ["unsorted-natures", /natures: .* repeated or out of order/],
      ["unsorted-items", /items: .* repeated or out of order/],
      ["picked-over-max", /picked_team_size exceeds max_team_size/],
      ["min-over-max", /min_team_size exceeds max_team_size/],
      ["stale-engine-data-hash", /engine_data_hash is not the hash/],
      ["unknown-species", /is not in the engine-data table/],
      ["foreign-ability", /is not one of its engine-data abilities/],
    ])("readTeamVocabulary refuses team-vocabulary/%s", (name, message) => {
      const file = `v1/team-vocabulary/reader-invalid/${name}.json`;
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readTeamVocabulary(committed(file), slimTable())).toThrow(TeamVocabularyError);
      expect(() => readTeamVocabulary(committed(file), slimTable())).toThrow(message);
    });

    // ADR-020 section 3: the role-set reader refuses what the profile cannot say, against the sample vocabulary.
    it.each([
      ["unsorted-species", /species: .* repeated or out of order/],
      ["duplicate-sets", /set 1 is repeated or out of order/],
      ["unsorted-sets", /set 1 is repeated or out of order/],
      ["unsorted-moves", /moves: .* repeated or out of order/],
      ["unknown-species", /is not in the vocabulary roster/],
      ["foreign-move", /is not in its roster move pool/],
      ["foreign-ability", /is not in its roster abilities/],
      ["stale-vocabulary-hash", /vocabulary_hash is not the hash/],
    ])("readRoleSetTable refuses role-set-table/%s", (name, message) => {
      const file = `v1/role-set-table/reader-invalid/${name}.json`;
      const vocabulary = readTeamVocabulary(committed("v1/team-vocabulary/valid/golden.json"), slimTable());
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readRoleSetTable(committed(file), vocabulary)).toThrow(RoleSetError);
      expect(() => readRoleSetTable(committed(file), vocabulary)).toThrow(message);
    });

    // #1164: the move-class reader refuses what the profile cannot say, against the complete engine-data table.
    it.each([
      ["unsorted-class", /repeated or out of order/],
      ["duplicate-id", /repeated or out of order/],
      ["foreign-move", /is not a move of the engine-data table/],
      ["status-incomplete", /status class is not exactly the Status moves/],
      ["stale-engine-data-hash", /another engine-data table/],
    ])("readMoveClassTable refuses move-class-table/%s", (name, message) => {
      const file = `v1/move-class-table/reader-invalid/${name}.json`;
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readMoveClassTable(committed(file), table)).toThrow(MoveClassError);
      expect(() => readMoveClassTable(committed(file), table)).toThrow(message);
    });

    it("accepts the valid move-class sample, with and without the engine-data table", () => {
      expect(readMoveClassTable(committed("v1/move-class-table/valid/golden.json"), table).classes.protection).toContain("protect");
      expect(readMoveClassTable(committed("v1/move-class-table/valid/golden.json")).classes.status.length).toBeGreaterThan(0);
    });

    it("accepts the valid role-set sample, with and without its vocabulary", () => {
      const vocabulary = readTeamVocabulary(committed("v1/team-vocabulary/valid/golden.json"), slimTable());
      expect(readRoleSetTable(committed("v1/role-set-table/valid/golden.json"), vocabulary).species).toHaveLength(2);
      expect(readRoleSetTable(committed("v1/role-set-table/valid/golden.json")).species).toHaveLength(2);
    });

    it.each([
      ["team-hash-mismatch", /team_hash is not the hash/],
      ["canonical-hash-mismatch", /canonical_team_hash is not the hash/],
      ["paste-not-engine-export", /not the engine's own export/],
      ["paste-unreproduced-line", /refused by the pinned engine/],
      ["duplicate-label-ids", /label ids: a value is repeated/],
      ["labels-out-of-order", /labels\[0\] is fake_out, but the label set's is speed_control/],
      ["value-not-in-label", /sideways is not one of its values/],
      ["foreign-label-set", /label_set_hash is not the hash/],
    ])("readTeamRecord refuses team-record/%s", (name, message) => {
      const file = `v1/team-record/reader-invalid/${name}.json`;
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readTeamRecord(engine, committed(file), labelSet())).toThrow(TeamRecordError);
      expect(() => readTeamRecord(engine, committed(file), labelSet())).toThrow(message);
    });

    it.each([
      ["duplicate-label-ids", /label ids: a value is repeated/],
      ["duplicate-values", /values: a value is repeated/],
      ["default-is-a-value", /the default yes is also a listed value/],
      ["unsorted-ids", /has_move ids: .* repeated or out of order/],
      ["unknown-engine-id", /nosuchmove is not in the engine-data table/],
    ])("readTeamLabelSet refuses team-label-set/%s", (name, message) => {
      const file = `v1/team-label-set/reader-invalid/${name}.json`;
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readTeamLabelSet(committed(file), table)).toThrow(TeamRecordError);
      expect(() => readTeamLabelSet(committed(file), table)).toThrow(message);
    });

    it.each([
      ["unsorted-item-weights", /item_weights: .* repeated or out of order/],
      ["duplicate-item-weights", /item_weights: .* repeated or out of order/],
      ["unknown-item", /nosuchitem is not in the engine-data table/],
      ["shares-not-1000", /shares add up to 900, not 1000/],
      ["components-unsorted", /proposal components: .* repeated or out of order/],
      ["duplicate-kind", /proposal components: .* repeated or out of order/],
    ])("readTeamGeneratorConfig refuses team-generator-config/%s", (name, message) => {
      const file = `v1/team-generator-config/reader-invalid/${name}.json`;
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readTeamGeneratorConfig(committed(file), table)).toThrow(TeamRecordError);
      expect(() => readTeamGeneratorConfig(committed(file), table)).toThrow(message);
    });

    it.each([
      ["splits-out-of-order", /splits are repeated or not in the order/],
      ["merged-stratum-missing", /merged stratum 3 has no cell/],
      ["stratum-not-lowest-member", /is not its lowest member/],
      ["split-cell-is-a-member", /is a member of merged stratum 0/],
      ["teams-not-quota-sum", /is not the sum of its quotas/],
      ["evaluation-only-near-over-draws", /more near-reference drops than draws/],
      ["unsorted-cells", /cell .* is repeated or out of order/],
    ])("readTeamDatasetManifest refuses team-dataset-manifest/%s", (name, message) => {
      const file = `v1/team-dataset-manifest/reader-invalid/${name}.json`;
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readTeamDatasetManifest(committed(file))).toThrow(TeamRecordError);
      expect(() => readTeamDatasetManifest(committed(file))).toThrow(message);
    });

    it.each([
      ["unsorted-dataset-hashes", /dataset_hashes: .* repeated or out of order/],
      ["wrong-logical-hash", /logical_snapshot_hash is not recomputed/],
      ["object-path-differs", /object_key is not pub\/v1\/shards/],
      ["ranges-do-not-tile", /cell ranges do not tile the shard/],
      ["ranges-out-of-order", /repeated or out of stratum order/],
      ["rows-not-range-sum", /is not the sum of its cell ranges/],
      ["cells-not-shard-sum", /rows is not the shards' sum/],
      ["cells-missing", /do not list exactly the cells/],
      ["cells-out-of-order", /cells: .* repeated or out of order/],
      ["shards-out-of-order", /shards: .* repeated or out of order/],
      ["duplicate-shard", /shard logical hashes: a value is repeated/],
    ])("readTeamSnapshotManifest refuses team-snapshot-manifest/%s", (name, message) => {
      const file = `v1/team-snapshot-manifest/reader-invalid/${name}.json`;
      expect(Object.keys(fresh)).toContain(file);
      expect(() => readTeamSnapshotManifest(committed(file))).toThrow(TeamRecordError);
      expect(() => readTeamSnapshotManifest(committed(file))).toThrow(message);
    });
  });

  // ADR-010 sections 6, 7 and O1: the evaluation readers refuse what the profile cannot say.
  it.each([
    ["v1/evaluation-parameters/reader-invalid/alpha-not-whole-ppm.json", readEvaluationParameters, "not a whole number of ppm"],
    ["v1/evaluation-parameters/reader-invalid/b-boot-too-small.json", readEvaluationParameters, "must exceed"],
    ["v1/evaluation-parameters/reader-invalid/r-cov-too-small.json", readEvaluationParameters, "at least 1 / alpha'"],
    ["v1/evaluation-parameters/reader-invalid/unsorted-baselines.json", readEvaluationParameters, "sorted and unique"],
    ["v1/evaluation-parameters/reader-invalid/seen-and-held-out.json", readEvaluationParameters, "both seen and held out"],
    ["v1/evaluation-parameters/reader-invalid/n-teams-below-floor.json", readEvaluationParameters, "below its floor"],
    ["v1/evaluation-parameters/reader-invalid/n-teams-without-floor.json", readEvaluationParameters, "n_teams is set"],
    ["v1/training-gate-rule/reader-invalid/unsorted-claims.json", readTrainingGateRule, "sorted by claim_id"],
    ["v1/training-gate-rule/reader-invalid/alternative-below-null.json", readTrainingGateRule, "must lie above"],
    ["v1/sealed-set-commitment/reader-invalid/strata-sum-mismatch.json", readSealedSetCommitment, "hold 32 teams"],
    ["v1/sealed-team-set-manifest/reader-invalid/unsorted-strata.json", readSealedTeamSetManifest, "sorted by stratum"],
    ["v1/sealed-team-set-manifest/reader-invalid/quota-sum-mismatch.json", readSealedTeamSetManifest, "sum to 32 but team_count is 33"],
    ["v1/retired-sealed-manifest/reader-invalid/seed-is-salt.json", readRetiredSealedManifest, "key and the salt must differ"],
    ["v1/sealed-set-commitment/reader-invalid/unsorted-strata.json", readSealedSetCommitment, "sorted by label"],
    ["v1/evaluation-plan/reader-invalid/candidate-roles-swapped.json", readEvaluationPlan, "battle checkpoint, then the preview"],
    ["v1/evaluation-plan/reader-invalid/unsorted-opponents.json", readEvaluationPlan, "sorted by opponent_id"],
    ["v1/evaluation-plan/reader-invalid/baseline-with-lineage.json", readEvaluationPlan, "no lineage"],
  ])("the evaluation reader refuses %s", (file, reader, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => reader(committed(file))).toThrow(EvaluationConfigError);
    expect(() => reader(committed(file))).toThrow(message);
  });

  it.each([
    ["v1/evaluation-register-entry/reader-invalid/reported-without-outcome-hash.json", "needs its outcome_hash"],
    ["v1/evaluation-register-entry/reader-invalid/failed-without-reason.json", "needs its reason"],
    ["v1/evaluation-register-entry/reader-invalid/unsorted-affected-candidates.json", "sorted and unique"],
    ["v1/evaluation-register-entry/reader-invalid/impossible-date.json", "not a real UTC date"],
  ])("readEntry refuses %s", (file, message) => {
    expect(Object.keys(fresh)).toContain(file);
    expect(() => readEntry(committed(file))).toThrow(RegisterError);
    expect(() => readEntry(committed(file))).toThrow(message);
  });

  it("the valid evaluation samples read, and the provisional parameters pair with the rule", () => {
    const rule = committed("v1/training-gate-rule/valid/v1.json");
    expect(readEvaluationConfig(committed("v1/evaluation-parameters/valid/provisional.json"), rule).parameters.max_turns).toBe(300);
    expect(readEvaluationConfig(committed("v1/evaluation-parameters/valid/complete.json"), rule).parameters.n_teams).toBe(32);
    expect(readEvaluationPlan(committed("v1/evaluation-plan/valid/registered.json")).set_id).toBe("set-1");
    expect(readSealedSetCommitment(committed("v1/sealed-set-commitment/valid/four-strata.json")).team_count).toBe(32);
    expect(readSealedTeamSetManifest(committed("v1/sealed-team-set-manifest/valid/four-strata.json")).team_count).toBe(32);
    expect(readRetiredSealedManifest(committed("v1/retired-sealed-manifest/valid/revealed.json")).set_id).toBe("set-1");
    for (const kind of ["set-commitment", "plan-registration", "l2a-recheck", "run-outcome", "set-retirement", "incident"]) {
      expect(readEntry(committed(`v1/evaluation-register-entry/valid/${kind}.json`)).schema_version).toBe(1);
    }
  });
});
