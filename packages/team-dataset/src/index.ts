export { AssignError, assignSplits, type PoolEntry } from "./assign-splits.ts";
export { checkTeamConfigs, labelProblems, TEAMS_CONFIG_DIR } from "./check-labels.ts";
export { recordHashes, recordsFile, writeDataset } from "./dataset-io.ts";
export { Binner, BinError, type Offer } from "./binner.ts";
export { type CliIo, runCli } from "./command.ts";
export { DedupeError, FileStage, KnownHashes, MemoryStage, referencePoolHash, sortedUnique } from "./dedupe.ts";
export { type Accepted, canonicalOrder, type Draw, Drawer, type Rejected } from "./draw.ts";
export { type CoverageReport, generate, type GenerateInput, GenerateError, type GenerateResult, type ReferencePool } from "./generate.ts";
export { cellCount, cellLabels, cellOf, LabelError, labelTeam, type LabelValue } from "./labeller.ts";
export { crossSplitNear, type NearDuplicates } from "./near-index.ts";
export { bitsOf, GateError, populationOf, proposalCoverage, roleSetsBound, roleSetsMapping, type ProposalCoverage, uniformBound, usageBound, usageBounds, usageMapping } from "./pilot-gates.ts";
export { type Pilot, PilotError, readPilot, runPilot } from "./pilot.ts";
export { groupKey, manifestPlan, planQuotas, PlanError, type QuotaPlan, type Split, SPLITS, type SplitSizes, type Stratum } from "./plan.ts";
export { drawStatPoints, Proposal, ProposalError } from "./proposal.ts";
export { type BeliefWorldsFiles, BeliefWorldsError, beliefWorldsFactory, beliefWorldsFiles, createBeliefWorlds } from "./damage-aware-worlds.ts";
export { createOpponentTeams, type OpponentTeamCounts, type OpponentTeamPort, type TeamDraw, type TeamSourceResult } from "./opponent-teams.ts";
export { createPreviewSolvePorts, previewSolverPort } from "./preview-solver-port.ts";
export { progressPreviewSolveSetup } from "./progress-preview-solve-setup.ts";
export { createSearchWorlds, SearchWorldsError, type SearchWorldsContext, type SearchWorldsFiles, searchWorldsFiles } from "./search-worlds.ts";
export { type GeneratorSpreadSampler, generatorSpreadSampler, type StatPointSpread } from "./spread-sampler.ts";
export { fillQuantile, provision, type Provision } from "./provision.ts";
export { rangeSummary } from "./range.ts";
export { RejectionLog } from "./rejection-log.ts";
export { drawSeed, engineRng, pilotSeed, type Rng, StreamError } from "./stream.ts";
export {
  COMMITTED_SPLITS,
  type CommittedSplit,
  type DatasetContext,
  DatasetReadError,
  datasetHash,
  datasetSyntheticHashes,
  drawTrainingTeam,
  HASHES_FILE,
  type HashIndex,
  hashIndex,
  MANIFEST_FILE,
  readDataset,
  splitHashes,
  type SplitHashes,
  teamsFile,
  TrainingDrawError,
  type TrainingPool,
  trainingPool,
  type VerifiedDataset,
} from "./dataset-reader.ts";
export { datasetPoolDetail, datasetPoolSource, datasetTeamPool } from "./loop-pool.ts";
export { datasetTrainingHashes, datasetValidationPool } from "./progress-pool.ts";
export { nativeGenerationRunner } from "./native-run.ts";
export { progressSearchSetup } from "./progress-search-setup.ts";
export {
  committedDatasetHashes,
  differing,
  FixtureError,
  type FixtureInputs,
  type FixtureRun,
  loadFixtureInputs,
  readFixtureRun,
  recordedPilot,
  regenerate,
  writeFixtures,
} from "./fixtures.ts";
export {
  fillSealed,
  type FillArgs,
  type FillResult,
  generateSealedSet,
  type KnownTeam,
  loadSealedTeamHashes,
  NearIndex,
  readStoredSet,
  referenceTeams,
  SEALED_FILES,
  type SealedGenerateInput,
  type SealedGenerateResult,
  SealedError,
  type SealedPlan,
  sealedBudget,
  sealedPlan,
  sealedQuotas,
  SealedShortfallError,
  type SealedTeam,
  SealedTeamHashes,
  setDirOf,
  type StoredSet,
  teamDistance,
} from "./sealed.ts";
export { readRevealDir, REVEAL_FILES, retireSealedSet, revealHash, revealOf, SealedRetireError, SealedVerifyError, verifyRetiredSealed, type VerifyInput, type VerifyReport } from "./sealed-retire.ts";
export { assertPrivateStore, SealedStoreError } from "./sealed-store.ts";
export { runSealedCli, type SealedCliIo } from "./sealed-command.ts";
export * from "./shards/index.ts";
export * from "./duckdb/index.ts";
export { listPool, type ListedSet, type ListedTeam, type PoolListing } from "./pool-listing.ts";
export { drawRolePicks, type RolePick, RoleSetProposalError, type RoleSetsSource, roleSetsSource } from "./role-set-proposal.ts";
export { pickWeighted, type UsageSource, UsageProposalError, UsageSampler, usageMembers, usageSource } from "./usage-proposal.ts";
export { createBeliefFeatures, evidenceKey, type BeliefFeaturesContext } from "./belief-features.ts";
export {
  buildRunInputs,
  DATASET_DIR,
  fetchRunInputs,
  fileKey,
  filesPrefix,
  inputsPrefix,
  manifestKey,
  RUN_CONFIG_FILE,
  RUN_INPUT_REFUSALS,
  RunInputError,
  runInputLayout,
  type BuildRunInputsInput,
  type FetchedRunInputs,
  type FetchRunInputsInput,
  type RunInputRefusal,
  type RunInputs,
  uploadRunInputs,
} from "./run-inputs.ts";
export { runInputsCli, type RunInputsDeps } from "./run-inputs-cli.ts";
export * from "./publish/index.ts";
export { type MixedPoolCheck, mixedPoolCheck, type MixedPoolInput } from "./mixed-pool-check.ts";
export { comparisonMain, type ComparisonPorts } from "./engine-comparison-command.ts";
export { mixedPoolCommand, type MixedPoolReport } from "./mixed-pool-command.ts";
export { pointsOf, type PublicPool, publicPool, PUBLIC_TEAMS_FORMAT, type PublicTeams, PublicTeamRefusal, type PublicTeamsReport, readPublicTeams, reportOf } from "./public-teams.ts";
export { type LineUp, lineUp, nearCopy, nearCopyGroups } from "./near-copies.ts";
export { buildPublicTeams, readIntake, writePublicTeams } from "./public-teams-build.ts";
