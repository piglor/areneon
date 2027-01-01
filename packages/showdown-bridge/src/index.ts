export { actorRule, NoCandidateError } from "./actor-rule.ts";
export {
  randomBelow,
  randomLegal,
  randomLegalActor,
  type RandomLegalState,
  RandomStateError,
} from "./random-legal.ts";
export { pendingFirstActor } from "./random-corpus.ts";
export {
  type Candidate,
  type CandidateSet,
  enumerateCandidates,
  EnumerationError,
} from "./choices.ts";
export { CANDIDATE_RULE, decisionWaiting, episodeWaiting, type OwnChoice, turnChoiceKnown, waitingSlots, withoutTurnChoice, withRecordedSwitches, withTakenSlots, withTurnChoice, withWaitingSwitches } from "./waiting-switches.ts";
export {
  type ChoiceJudge,
  CloneJudge,
  EnumeratorDefectError,
  judgeSubmission,
  JudgeStateError,
  type LegalChoiceOptions,
  type LegalChoiceSet,
  legalChoiceSet,
  type SubmissionVerdict,
  type Verdict,
} from "./choice-judge.ts";
export {
  ENGINE_DATA_FILE,
  ENGINE_DATA_SUMMARY,
  type EngineData,
  EngineDataError,
  engineDataHash,
  engineDataPath,
  engineDataSummary,
  exportEngineData,
  readEngineData,
  readEngineDataAny,
} from "./engine-data.ts";
export {
  DEFAULT_SHOWDOWN_DIR,
  type Engine,
  EngineError,
  loadEngine,
  PINNED_SHOWDOWN_COMMIT,
  type PokemonSet,
  type SimBattle,
  type SimSide,
  type StatTable,
  verifyShowdownCheckout,
} from "./engine.ts";
export {
  type BattleObservation,
  buildObservation,
  type Observation,
  ObservationError,
  type ObservationInput,
  type PlayerChannel,
  type PreviewObservation,
  type Sha256,
} from "./observation.ts";
export { assertOwnTeamStats, OwnTeamStatsError } from "./own-team-stats.ts";
export { continueChannel, nodeSha256, observe, playerChannel, recordedChannel } from "./player-channel.ts";
export { answersRequest, type Collection, type CollectionInput, type Episode, episodeHash, type Recommendation, rightsFor } from "./episode.ts";
export {
  type EvaluationRunInput,
  type EvaluationRunManifest,
  evaluationRunManifest,
  loadTrainingSet,
  readEvaluationRunManifest,
  readTrainingExample,
  readTrainingSet,
  type StoredEpisode,
  type StoredTrainingInput,
  readSpool,
  readSpoolBody,
  spoolExamples,
  spoolSetupDigest,
  type TrainingExample,
  type TrainingInput,
  TrainingLoaderError,
  type TrainingSet,
  type TrainingStream,
  type TrainSetup,
  buildSheets,
  episodeSheets,
  type EpisodeSheets,
  sheetTask,
  type SheetTask,
  trainingExample,
  writeStoredTrainingStream,
  writeTrainingStream,
} from "./training-loader.ts";
export {
  loadPrivateTrainingSet,
  PRIVATE_LOADER_REFUSALS,
  type PrivateEpisodeInput,
  type PrivateLoaderRefusal,
  type PrivateTrainingInput,
  PrivateTrainingLoaderError,
} from "./private-training-loader.ts";
export { checkPrivateComponents, joinPrivateComponent, type JoinedTeams, type JoinRefusal, privateCount, withoutTeams } from "./private-component.ts";
export { interimPoolSource, type NativeEarlyStart, type NativeGenerationContext, type NativeGenerationRunner, type NativeRunHost, type NativeRunSetup, type PoolSource, closeOnSignals, runGenerationCli, type ServedPair, ServiceLifetimeError, UsageError } from "./generation-cli.ts";
export { GENERATION_SESSION_FORMAT, parseSessionLine, SessionRequestError } from "./generation-session.ts";
export { SERVED_WEIGHTS_FILE, SERVED_WEIGHTS_FORMAT, type ServedWeights, servedWeights } from "./served-weights.ts";
export { ALLOWED_DIFFERING_FIELDS, approvedFeatureSetRebind, FEATURE_SET_REBIND_FILE, type FeatureSetRebind, FeatureSetRebindError, featureSetRebindSha256, readFeatureSetRebind, unchangedHash, withoutFields } from "./feature-set-rebind.ts";
export { DAMAGE_AWARE_V2_POLICY_ID, DAMAGE_AWARE_V3_POLICY_ID, DAMAGE_AWARE_V4_POLICY_ID, DAMAGE_AWARE_V5_POLICY_ID, DAMAGE_AWARE_V6_POLICY_ID, DAMAGE_AWARE_V7_POLICY_ID, type DamageAwareSetup, damageAwareSetup, damageAwareSetupV2, type ComputedFeatureSetup, computedFeatureSetup, type FeatureSetup, featureSetup, GenerationError, LABEL_CONFIG_NAME, labelSetup, type RunSheetSetup, type SearchSetupFactory, sheetSetup, type PoolRequest, type PoolShape, type PrivateComponent, poolShape, gameSheetByOpponent, planGeneration, type TrainingPool as GenerationTeamPool, playGeneration } from "./league-generation.ts";
export { battleBackendOf, readTrainingRunConfig, runConfigHash, type TrainingRunConfig, TrainingRunConfigError } from "./training-run-config.ts";
export { type CloneRunConfig, CloneRunConfigError, cloneRunConfigHash, readCloneRunConfig } from "./clone-run-config.ts";
export { decisionObservations, EpisodeError, episodeFromRecord, type EpisodeOptions, type EpisodeSource, readEpisode, readEpisodeObserved } from "./episode-io.ts";
export {
  NativeRecordError,
  type NativeRecordCode,
  nativeEpisodeSource,
  nativeSeatEpisodes,
  NATIVE_CANDIDATE_RULE,
  type NativeForfeit,
  type NativeGameRecord,
  type NativePool,
  type NativeSkip,
  SKIP_CAUSES,
  SKIP_READER_CAPACITY,
  SKIP_REFUSED_CHOICE,
  type SkipCause,
  skipCap,
  type HeldRecord,
  isHeld,
} from "./native-episode.ts";
export { type AuditDifference, NativeAuditError, type NativeAttemptResult, type WrittenDecision, type WrittenSeat, type NativeWriterFs, type NativeWriterOptions, type BuiltSheets, type SheetBuild, writeNativeAttempt, type WrittenRecord } from "./native-writer.ts";
export { type AttemptTask, type HeldTask, type RecordTask, type RecordTools, type RecordWriter, writeRecordTask } from "./native-record-task.ts";
export { type AuditDigest, type AuditExtras, type AuditSheet, auditNativeTensors, differingSheets, nativePlayRows, type TensorAudit, writeNativeRows } from "./native-rows.ts";
export {
  battleClass,
  type BattleClass,
  classOfSets,
  type DataClass,
  higherClass,
  stampTeam,
  type StampedTeam,
  type SyntheticTeamHashes,
  syntheticTeamHashes,
  teamHash,
} from "./team-class.ts";
export { webSha256 } from "./web-sha256.ts";
export {
  type ResolvedFormat,
  resolveFormat,
  UnsupportedFormatError,
  type VersionManifest,
} from "./formats.ts";
export { type ChannelCheck, checkChannel } from "./rules-channel.ts";
export {
  type ImportChannel,
  type ImportPlan,
  ImportPlanError,
  type ImportSnapshot,
  type ImportStep,
  type ImportStoredSnapshot,
  type KnownSnapshots,
  planImport,
  type ReleaseAsset,
  type ReleaseSource,
} from "./rules-import-plan.ts";
export {
  knownChannels,
  loadChannel,
  loadChannels,
  loadRulesSnapshot,
  parseChannel,
  RULES_SCHEMA_DIR,
} from "./rules-load.ts";
export {
  buildSnapshot,
  type ChannelFile,
  DEFAULT_RULES_DIR,
  type FormatRecord,
  formatRulesHash,
  formatRulesRecord,
  type FormatRulesRecord,
  type GapEvidence,
  type GapRecord,
  jcs,
  jcsBytes,
  type RegulationRecord,
  RulesError,
  rulesSnapshotHash,
  type RulesSnapshot,
  snapshotBytes,
  teamSheetsOf,
} from "./rules.ts";
export {
  type DecodedRequest,
  decodeRequest,
  type JsonObject,
  type ListedRequest,
  type ParsedRequest,
  parseRequest,
  RequestDecodeError,
  type RequestPhase,
} from "./request.ts";
export { decodeRequestShared } from "./request-shared.ts";
export { hashRequest, requestIdentityBytes, requestIdentityText } from "./request-bytes.ts";
export { canonicalJson, type Json, requestHash } from "./request-identity.ts";
export { serverOnlyLine, type StrippedLines, stripServerLines } from "./server-lines.ts";
export {
  exportPaste,
  importPaste,
  TeamImportError,
  type TeamVerdict,
  validateTeam,
} from "./teams.ts";
export {
  type Actor,
  type ActorContext,
  BattleAbortedError,
  type BattleOptions,
  type BattleRecord,
  declareReadsLegal,
  EngineCrashError,
  FORFEIT_CAUSES,
  type ForfeitCause,
  ForfeitSignal,
  type HiddenVerdicts,
  InvalidTeamError,
  type OmniscientLog,
  type Player,
  type PlayerIdentity,
  PlayersOptionError,
  replayActor,
  type RequestRecord,
  runBattle,
  validatePlayers,
} from "./runner.ts";
export {
  BaselineFailureError,
  type GameOutcome,
  type GuardOptions,
  guardActor,
  type IncidentClass,
  type LatencyBudget,
  type PlayedGame,
  playGame,
  PolicyWorkerError,
  UnsupportedCandidateError,
} from "./evaluation-harness.ts";
export { type PolicyActorOptions, policyActor, policyActors, type PolicyGameOptions, policyGame, type PolicySeat, RANDOM_PREVIEW_POLICY, randomPreviewSeed, type SamplerInput, sampleU } from "./policy-actor.ts";
export {
  contractVersions,
  type EvaluateQueryInput,
  type Evaluation,
  type ValueEvaluation,
  type ValueQueryInput,
  type EvaluationReply,
  encodeFrame,
  FULL_TEMPERATURE_PPM,
  type PlaySettings,
  type PolicyHandshake,
  type PolicyQuery,
  type PolicyQueryInput,
  PolicyProtocolError,
  policyId,
  type PolicyReply,
  readEvaluationReply,
  readHandshake,
  readPolicyQuery,
  readPolicyReply,
} from "./policy-protocol.ts";
export {
  type EvaluationClient,
  type PolicyClient,
  PolicyHandshakeError,
  PolicyReplyError,
  PolicyWorkerClient,
  type PolicyWorkerOptions,
} from "./policy-worker.ts";
export {
  canonicalTeamHash,
  type DatasetManifestContext,
  labelCellCount,
  logicalSnapshotHash,
  readTeamDatasetManifest,
  readTeamGeneratorConfig,
  readTeamLabelSet,
  readTeamRecord,
  readTeamRecordSets,
  readTeamSnapshotManifest,
  recordHash,
  shardLogicalHash,
  snapshotHash,
  type TeamDatasetManifest,
  type TeamGeneratorConfig,
  type TeamLabelSet,
  type TeamRecord,
  TeamRecordError,
  type TeamSnapshotManifest,
} from "./team-records.ts";
export {
  checkPrivateRecordSet,
  type PrivateTeamRecord,
  PrivateRecordError,
  readPrivateTeamRecord,
} from "./private-records.ts";
export {
  HOLDOUT_PPM,
  HOLDOUT_RULE,
  holdoutFlag,
  PrivateSnapshotError,
  type PrivateSnapshotManifest,
  privateLogicalSnapshotHash,
  privateSnapshotHash,
  readPrivateSnapshotManifest,
} from "./private-snapshot.ts";
export { type UsagePrior, UsagePriorError, readUsagePrior, usagePriorHash } from "./usage-prior.ts";
export { activeClosedSheetBelief, type ClosedSheetBelief, ClosedSheetPriorError, type ClosedSheetFiles, closedSheetFiles, fileNamedByHash, loadClosedSheetBelief, readClosedSheetBelief } from "./closed-sheet-prior.ts";
export { type UsageWeightTable, UsageWeightTableError, readUsageWeightTable, rootedWeight, usageTableHash } from "./usage-weight-table.ts";
export {
  ADMITTED_KINDS,
  STATE_CLASSES,
  STATE_ITEMS,
  STATE_ITEM_IDS,
  type StateClass,
  type StateItemId,
  type WorldWriters,
  WorldWritersError,
  loadWorldWriters,
  readWorldWriters,
  worldWritersHash,
} from "./world-writers.ts";
export { ITERATIVE_SOLVERS, loadPreviewSolveConfig, PREVIEW_SOLVE_POLICY_LABEL, type PreviewSolveConfig, PreviewSolveConfigError, previewSolveConfigHash, previewSolveIdentity, previewSolveIdentityHash, type PreviewSolveIdentityInputs, readPreviewSolveConfig } from "./preview-solve-config.ts";
export { LEAF_FORMAT, loadSearchConfig, readSearchConfig, type SearchConfig, SearchConfigError, searchConfigHash, searchIdentity, searchIdentityHash, type SearchIdentityInputs, SEARCH_POLICY_LABEL } from "./search-config.ts";
export { deriveRoleSetsPrior, ROLE_SETS_PRIOR_SCRIPT, RoleSetsPriorError, type RoleSetsPriorInput } from "./role-sets-prior.ts";
export { apportion, deriveMixturePrior, MIXTURE_DENOMINATOR, MIXTURE_PRIOR_SCRIPT, MixturePriorError, type MixturePriorInput, successiveInclusion } from "./mixture-prior.ts";
export { deriveGeneratorPrior, GENERATOR_PRIOR_SCRIPT, GeneratorPriorError, type GeneratorPriorInput, generatorConfigHash, megaHolderAbilities, megaPreviewSpecies } from "./generator-prior.ts";
export { DAMAGE_CHECK_FORMAT } from "./damage-check.ts";
export { SPEED_CHECK_FORMAT, evidenceCheckFormats } from "./speed-check.ts";
export { type BeliefConfig, BeliefConfigError, beliefConfigHash, readBeliefConfig } from "./belief-config.ts";
export {
  exportMoveClasses,
  MOVE_CLASS_NAMES,
  MOVE_CLASSES_FILE,
  MOVE_CLASSES_SUMMARY,
  MoveClassError,
  moveClassSummary,
  moveClassTableHash,
  readMoveClassTable,
  type MoveClassTable,
} from "./move-classes.ts";
export {
  type DroppedSet,
  exportRoleSets,
  exportRoleSetsReport,
  ROLE_SETS_FILE,
  ROLE_SETS_SUMMARY,
  readRoleSetTable,
  type RoleSetTable,
  RoleSetError,
  roleSetSourcePath,
  roleSetSummary,
  roleSetTableHash,
} from "./role-sets.ts";
export {
  exportTeamVocabulary,
  readTeamVocabulary,
  TEAM_VOCABULARY_FILE,
  TEAM_VOCABULARY_SUMMARY,
  type TeamVocabulary,
  TeamVocabularyError,
  teamVocabularyHash,
  teamVocabularySummary,
} from "./team-vocabulary.ts";
export {
  alphaPrimePpm,
  checkGateConsistency,
  covTolPpm,
  deriveClaims,
  type EvaluationConfig,
  EvaluationConfigError,
  type EvaluationParameters,
  halfWidthOf,
  isComplete,
  domainHash,
  maxHalfWidthPpm,
  normalQuantile,
  PPM,
  readEvaluationConfig,
  readEvaluationParameters,
  readTrainingGateRule,
  requireComplete,
  type TrainingGateRule,
} from "./evaluation-config.ts";
export {
  checkCommitment,
  checkPlan,
  checkReveal,
  commitmentHash,
  type EvaluationPlan,
  generateSecret,
  keyCommitment,
  planHash,
  readEvaluationPlan,
  readSealedSetCommitment,
  type SealedSetCommitment,
  setCommitment,
} from "./evaluation-plan.ts";
export {
  readRetiredSealedManifest,
  readSealedTeamSetManifest,
  type RetiredSealedManifest,
  retiredManifestHash,
  type SealedTeamSetManifest,
  sealedManifestHash,
  stratumLabel,
} from "./sealed-records.ts";
export {
  appendEntry,
  assertPlanPublished,
  assertRetirementPublished,
  checkHeads,
  type EvaluationRegisterEntry,
  type EvaluationRegisterHead,
  GENESIS,
  entryHash,
  readEntry,
  readHead,
  RegisterError,
  type RegisterState,
  verifyRegister,
} from "./evaluation-register.ts";
export { readPublishedHeads, runEvaluationCli } from "./evaluation-cli.ts";
export {
  buildLeagueRunRecord,
  buildLeagueRunRecordV2,
  checkLeagueRunRecord,
  type FactSeat,
  type LeagueRunFactsV2,
  type LeagueRunFacts,
  type LeagueRunRecord,
  LeagueRunRecordError,
  type LeagueRunRecordV2,
  leagueRunRecordHash,
  readAnyLeagueRunRecord,
  readLeagueRunRecord,
  readLeagueRunRecordV2,
} from "./league-run-record.ts";
export { ARCHIVED_RUN_CONFIG, generationName, holdsGames, isArchivedRunFile, isGrowingRunFile, readRunArchiveIndex, type RunArchiveFile, type RunArchiveIndex, RunArchiveIndexError, runArchiveIndexBytes, runArchiveIndexHash, type RunArchivePart, sameArchive } from "./run-archive-index.ts";
export { assertCampaignEvidence, campaignCanGoOn, isUnlistedCampaignFile, readRunCampaignFiles, type RunCampaignFiles, RunCampaignFilesError, runCampaignFilesBytes } from "./run-campaign-files.ts";
export { readRunClaim, type RunClaim, runClaimBytes, RunClaimError } from "./run-claim.ts";
export { checkFollows, readRunWatchRecord, readRunWatchRecords, type RunWatchRecord, RunWatchRecordError, runWatchRecordBytes, runWatchRecordHash } from "./run-watch-record.ts";
export { isSafeRelativePath, readRunInputManifest, type RunInputFile, type RunInputManifest, RunInputManifestError, runInputManifestBytes, runInputManifestHash } from "./run-input-manifest.ts";
export { readShareFailure, type ShareFailure, shareFailureBytes, ShareFailureError } from "./share-failure.ts";
export { readShareManifest, type ShareManifest, ShareManifestError, shareManifestBytes, shareManifestHash, type SharePart } from "./share-manifest.ts";
export { gamesOfShare, readShareOrder, type ShareOrder, ShareOrderError, shareOrderBytes, shareOrderHash } from "./share-order.ts";
export { checkLadderRecord, type LadderRecord, LadderRecordError, LADDER_REFERENCE_ANCHOR, LADDER_REFERENCE_STRENGTH, ladderRecordHash, readLadderRecord } from "./ladder-record.ts";
export { type AssumedSet, type AssumedSetContext, AssumedSetError, assumedHp, buildAssumedSet, buildWorldAssumedSet, WorldMismatchError, type WorldSetLike } from "./damage-aware-assumed-set.ts";
export { type LegalityWorldSet, type SetLegalityPort, createSetLegality } from "./set-legality.ts";
export {
  type AnyDamageAwareConfig,
  DAMAGE_AWARE_CONFIG_DIR,
  type DamageAwareConfig,
  DamageAwareConfigError,
  type DamageAwareConfigV2,
  damageAwareConfigHash,
  loadDamageAwareConfig,
  loadDamageAwareConfigV2,
  readDamageAwareConfig,
  readDamageAwareConfigV2,
} from "./damage-aware-config.ts";
export {
  checkMechanicsConfig,
  loadMechanicsConfig,
  MECHANICS_CONFIG_DIR,
  type MechanicsConfig,
  MechanicsConfigError,
  mechanicsConfigHash,
  readMechanicsConfig,
} from "./mechanics-config.ts";
export { type MechanicsContext, MechanicsProbeError, type ProbeEnvelope, type ProbeOutcome, probeEnvelope, probeMechanics } from "./mechanics-probe.ts";
export { probeOutcomeVariant } from "./probe-outcome-variant.ts";
export { historyVariants, type ResolvedHistory } from "./mechanics-history.ts";
export { noteObservation, type OutcomeObservation, observationOf } from "./mechanics-outcome.ts";
export { championsStat, computeBatch, KERNEL_FORMAT, KernelAbstain, type KernelContext, prepareQuery, rollOutcomes, staged } from "./damage-kernel.ts";
export { blockingHooks, hooksOf, INERT_HOOKS, type KernelData, KernelDataError, kernelData, type KernelMove, type KernelSpecies, SIM_SOURCES, simLiterals, STATUS_HOOKS } from "./damage-kernel-data.ts";
export { type KernelEffect, type KernelEffects, KernelEffectsError, kernelEffectsHash, loadKernelEffects, readKernelEffects } from "./damage-kernel-effects.ts";
export { abstained, type KernelBackend, KernelBackendError, type KernelBackendOptions, type KernelCounts, kernelBackend } from "./damage-kernel-backend.ts";
export {
  declaredSets,
  type MechanicsQuery,
  MechanicsQueryError,
  mechanicsQueryHash,
  type ParsedMechanicsQuery,
  readMechanicsQuery,
} from "./mechanics-query.ts";
export {
  buildResult,
  MECHANICS_ADAPTER_FORMAT,
  type MechanicsResult,
  MechanicsResultError,
  readMechanicsResult,
} from "./mechanics-result.ts";
export { checkScenario, ScenarioError, scenarioFormatId } from "./mechanics-scenario.ts";
export { checkSheetVariants, SHEET_VARIANT_KEYS, SheetVariantError, sheetVariantPairs } from "./sheet-variants.ts";
export { assertSheetBinding, sheetRegimeIn, sheetRegimeOf, type TeamSheets } from "./team-sheet-binding.ts";
export { checkPlanRegimes, closedGameCount, planFormats, regimeCounts, regimeDigest, resolveRegimes, selfPlayRegimes, SHEET_REGIME_PURPOSE, SheetRegimeError, sortManifests, type RegimeManifests, type SheetRegime } from "./sheet-regimes.ts";
export {
  type GameStreams,
  LEAGUE_SEED_DERIVATION,
  leagueBattleSeed,
  calibrationGameStreams,
  leagueGameStreams,
  LEAGUE_TEAM_SOURCE_PURPOSE,
  privateTeamSource,
  type PolicyStreamLabel,
  policyStreamLabel,
} from "./league-seed.ts";
export { checkPopulationConfig, memberDir, membersPlaying, playPopulationEntries, playPopulationGeneration, type PopulationEntry, type PopulationMember, type PopulationOptions, type PopulationResult, writePopulationGeneration } from "./population-generation.ts";
export { CALIBRATION_FORMAT, type CalibrationGameRow, type CalibrationResult, playCalibration, writeCalibration } from "./population-calibration.ts";
export { ANCHOR_ACTORS, calibrationAnchors, type CalibrationGamePlan, planCalibration, memberLabel, planPopulation, type PopulationGamePlan, PopulationPlanError, POPULATION_PLAN_FORMAT, seatCounts, populationShards } from "./population-plan.ts";
export { populationDraw, POPULATION_SEED_DERIVATION, POPULATION_SEED_PURPOSES, type PopulationSeedPurpose } from "./population-seed.ts";
export {
  DAMAGE_AWARE_POLICY_ID,
  DAMAGE_AWARE_VERSIONS,
  type DamageAwareVersion,
  type ExtraMode,
  damageAwareMatchPrefix,
  damageAwareVersionPolicyId,
  playProgress,
  PROGRESS_BASELINES,
  PROGRESS_MODES,
  ProgressError,
  type ProgressMode,
  type ProgressOptions,
  type ProgressPool,
  buildProgressGameRecord,
  type GameFacts,
  progressPlan,
  type ProgressResult,
  type ProgressTeam,
  writeProgress,
} from "./progress-evaluation.ts";
export { type ExtraPlay, matchSuffix, modeName, parseExtraMode, parseModes, ProgressModeError } from "./progress-modes.ts";
export { EVAL_DATASET_FLAGS, type EvalDataset, readEvalDataset, withEvalDataset } from "./eval-dataset.ts";
export { committedPlanSeeds, frozenPairClient, openFormatOf, pairFeatureSetup, pairSheetSetup, type ProgressPoolSource, type ProgressPorts, runProgressCli } from "./progress-cli.ts";
export { controlSeat, searchCountsRecord, searchSeat } from "./search-progress.ts";
export { solveControlSeat, solveCountsRecord, solveSeat } from "./preview-solve-progress.ts";
export { H2H_FILE, runScriptedH2HCli } from "./scripted-h2h-cli.ts";
export {
  type ScriptedGameRow,
  type ScriptedHeadToHeadRecord,
  ScriptedH2HRecordError,
  scriptedH2HRecordHash,
  SCRIPTED_H2H_LABEL,
  playsOnBelief,
  readScriptedH2HRecord,
  sumBeliefCounts,
  tallyScripted,
} from "./scripted-h2h-record.ts";
export {
  type ArmReport,
  CLOCK_TICK_MS,
  HOUR_MS,
  perHour,
  type Phase as ThroughputPhase,
  type Rates as ThroughputRates,
  ratesOf,
  readArmReport,
  readThroughputRecord,
  type Role as ThroughputRole,
  type ThroughputRecord,
  ThroughputRecordError,
  throughputRecordHash,
  type VoidReason,
  voidReasonsOf,
} from "./throughput-record.ts";
export { BEST_RESPONSE_FILE, type BestResponsePorts, parseLeaf, runBestResponseCli } from "./best-response-cli.ts";
export {
  ALL_COLUMNS,
  BEST_RESPONSE_FORMAT,
  type BestResponseClient,
  BestResponseError,
  type BestResponseOptions,
  chooseResponse,
  columnWeights,
  decidePreview,
  type PlayMode,
  playBestResponse,
  type PreviewContext,
  type PreviewResult,
  RESPONDER_PURPOSE,
  type ResponderArm,
  type ResponderDeps,
  type ResponderSettings,
  type ResponderTeamDraw,
  type ResponderTeamPort,
  type ResponderTeamSource,
  responderStream,
} from "./best-response.ts";
export {
  BEST_RESPONSE_ARMS,
  BEST_RESPONSE_LABEL,
  type BestResponseArm,
  type BestResponseOutcome,
  type BestResponseRecord,
  BestResponseRecordError,
  bestResponseRecordHash,
  readBestResponseRecord,
  tallyArm,
} from "./best-response-record.ts";
export { type ArmGameReport, buildScriptedRecord, playScriptedGames, SCRIPTED_POLICY_IDS, ScriptedH2HError, type ScriptedArm, scriptedArm, type ScriptedArmContext, type ScriptedPlayOptions } from "./scripted-h2h.ts";
export {
  omniscientLogHash,
  progressRecordHash,
  type ProgressEvaluationRecord,
  type ProgressEvaluationRecordV2,
  type ProgressEvaluationRecordV3,
  type ProgressGameRecord,
  type ProgressGameRecordV2,
  type PairedEvaluationRecord,
  type StoredGameRecord,
  ProgressRecordError,
  readProgressEvaluationRecord,
  readProgressEvaluationRecordV2,
  readProgressEvaluationRecordV3,
  readProgressGameRecord,
  readProgressGameRecordV2,
} from "./progress-records.ts";
export {
  PROGRESS_PAIRING,
  PROGRESS_SEED_DERIVATION,
  progressGameStreams,
  progressPairs,
  type ProgressStreams,
} from "./progress-seed.ts";
export { parseJointChoice, ChoiceParseError, type SlotPart } from "./damage-aware-choice.ts";
export {
  BELIEF_DEFECTS,
  type BeliefWorldsContext,
  type BeliefWorldsFactory,
  type BeliefWorldsPort,
  refusalCode,
  type SampledWorldsLike,
  WORLDS_PURPOSE,
  type WorldLike,
  type WorldSlotLike,
  worldsStream,
} from "./damage-aware-worlds.ts";
export {
  type BeliefCounts,
  type DamageAwareActor,
  type DamageAwareCounts,
  DamageAwareError,
  type DamageAwareOptions,
  type DamageAwareReport,
  damageAwareActor,
} from "./damage-aware-actor.ts";
export {
  DAMAGE_AWARE_NAME,
  type DamageAwareIdentity,
  damageAwareIdentity,
  damageAwareIdentityHash,
  damageAwarePolicyId,
} from "./damage-aware-identity.ts";
export { actsBefore, canKnockOut, critChancePpm, DAMAGE_VALUE_FORMAT, damageValue, discounted, rollsValue } from "./damage-aware-score.ts";
export {
  BELIEF_FEATURES_FORMAT,
  BELIEF_THREATS_FORMAT,
  BELIEF_THREATS_PER_FOE,
  type BeliefThreatsSetup,
  type BeliefFeatureCounts,
  type BeliefFeatureSetup,
  type CandidateFeatures,
  candidateFeatures,
  createFeatureMemo,
  FEATURE_SET,
  FEATURE_SET_3,
  FEATURE_SET_BELIEF,
  FeatureBuildError,
  type FeatureConfigs,
  type FeatureMemo,
  type FeatureRow,
  type FeatureSetId,
  type FeatureSetIdentity,
  featureSetHash,
  featureSetIdentity,
} from "./candidate-features.ts";
export {
  type CandidateFeatures2,
  candidateFeatures2,
  FEATURE_SET_2,
  type FoePriorityRow,
  type OrderReason,
  type OwnPriorityRow,
  type SpeedRow,
  type ThreatRow,
} from "./candidate-features-2.ts";
export { type BeliefThreatRow, type CandidateFeatures3, candidateFeatures3 } from "./candidate-features-3.ts";
export { type CandidateFeaturesBelief, candidateFeaturesBelief, FEATURE_WORLDS_PURPOSE, featureWorldsStream, meanRows } from "./candidate-features-belief.ts";
export { type BenchDecision, episodeDecisions, estimateWallTime, progressDecisions, type ProgressGame, runBench, type Skipped } from "./feature-bench.ts";
export { type AnyCandidateFeatures, buildFeatures, configuredSetHash, featureSetOf, isFeatureSetId } from "./feature-build.ts";
export {
  checkTeacherSettings,
  planTeacher,
  playTeacherRun,
  type TeacherEntry,
  type TeacherReport,
  type TeacherResult,
  type TeacherSettings,
  teacherPolicyId,
  writeTeacherRun,
} from "./teacher-generation.ts";
export { runTeacherCli } from "./teacher-cli.ts";
export { OWN_TEAMS as AGENTS_WITH_OWN_TEAMS } from "./agent-permission.ts";
export {
  agentRefusalCode,
  assertGuardedChild,
  assertOwnerSession,
  OWNER_SESSION_REFUSALS,
  OwnerSessionError,
  type OwnerSession,
  type OwnerSessionCode,
} from "./owner-session.ts";
export {
  assertPrivateRoot,
  PRIVATE_ROOT_REFUSALS,
  PrivateRootError,
  privateRootFile,
  type PrivateRootCode,
  writePrivateFile,
} from "./private-root.ts";
export { PRIVATE_TEST_REFUSALS, PrivateTestRefusal, type PrivateTestRefusalCode, type PrivateTestSeams, type PrivateTestSources, privateTestTeams, runPrivateTestCli, stagedTeams, type TestTeams, withFrozenPairs, type FrozenPair, type FrozenPairs } from "./private-test-cli.ts";
export { opponentName, PRIVATE_TEST_LABEL, type PrivateTestMatch, type PrivateTestRecord, PrivateTestRecordError, privateTestAllowed, privateTestRecordHash, readPrivateTestRecord } from "./private-test-record.ts";
export { checkSalt, PRIVATE_TEST_PAIRING, PRIVATE_TEST_SEED_DERIVATION, privateTestCommitment, privateTestPairs, privateTestStreams } from "./private-test-seed.ts";
export { pairsAvailable, type PrivateTestOptions, type PrivateTestResult, type PrivateTestTeam, playPrivateTest } from "./private-test.ts";
export { privateDataRoot, teamFiles } from "./private-team-source.ts";
export {
  createWorldBuilder,
  type Resample,
  type ScenarioWorld,
  type WorldBuilder,
  type WorldCheck,
  type WorldContext,
  type WorldCounts,
  type WorldInput,
  type WorldOpponent,
  type WorldOpponentMember,
  type WorldPokemonRef,
  type WorldRefusal,
  WORLD_BUILDER_FORMAT,
  WORLD_CHECKS,
  WORLD_REFUSAL_CODES,
  type WorldRefusalCode,
  type WorldResult,
} from "./world-builder.ts";
export { type CheckFailure, type ConditionSnapshot, type Remainder, firstDifference, plainRequest, v2Candidates, v2Request, v4Conditions, v4Durations } from "./world-checks.ts";
export { type RedrawCounts, type Redrawer, createRedrawer } from "./world-redraw.ts";
export {
  type DecisionWorlds,
  EVIDENCE_CLASSES,
  type EvidenceClass,
  evidenceClass,
  GENERATOR_MATCHED_LABEL,
  mapWorld,
  PRIOR_KINDS,
  type PriorKind,
  type RefusedWorld,
  ROLE_SETS_LABEL,
  SEARCH_HP_ROUNDING,
  SEARCH_PURPOSE,
  searchStream,
  type ValidWorld,
  createWorldSampler,
  type WorldRequest,
  type WorldSampler,
  type WorldSamplerContext,
  type WorldSamplerCounts,
  type WorldSamplerSettings,
  type WorldSamplePort,
  type WorldSource,
  type WorldSourceResult,
  WorldMappingError,
} from "./world-sampler.ts";
export { leaveOutOf, type LeaveOut, type ScenarioCounts, type TrapEffects, TrapEffectsError } from "./trap-effects.ts";
export { TRAPPING_CHECK_FORMAT, createTrappingCheck, type TrapCandidate, type TrapLevel, type TrappingCheckContext, type TrappingCheckInput, type TrappingCheckPort } from "./trapping-check.ts";
export { createReplyModel, REPLY_MODEL_FORMAT, ReplyModelError, type ReplyModel } from "./reply-model.ts";
export {
  DROP_REASONS,
  type DropReason,
  engineSeed,
  FALLBACK_REASONS,
  replyIndex,
  SearchError,
  searchActor,
  type SearchActor,
  type SearchActorOptions,
  type SearchCounts,
  type SearchDecision,
  type SearchInput,
  searchPolicy,
  type SearchReport,
  searchSetup,
  searchSkipReason,
  type SearchSkipReason,
  type SearchSetup,
  type SearchSetupInput,
} from "./search-actor.ts";
export { type LabelDecision, type LabelInput, qPpm, type SearchDecisionDeps, searchDecision, searchLabel } from "./search-decision.ts";
export {
  type EpisodeLabels,
  LABEL_FILE_FORMAT,
  LABEL_PURPOSE,
  LABEL_REFUSALS,
  type LabelContext,
  type LabelEpisodeRef,
  LabelError,
  labelCounts,
  labelEpisode,
  labelPolicy,
  readLabelError,
  type LabelRefusal,
  labelSelected,
  type LabelSetup,
  type LabelStreamInput,
  type LabelStreamResult,
  type LabelTotals,
  type LabelledDecision,
  MAX_MISSING_PERCENT,
  readEpisodeLabels,
  writeEpisodeLabels,
  writeLabelFiles,
  writeLabelStream,
} from "./search-labeller.ts";
export { worldRequestOf } from "./search-actor.ts";
export { searchedIndices, slotCover } from "./search-set.ts";
export { hpKoDifferential, outcomeScore } from "./search-leaf.ts";
export { playerView } from "./search-turn.ts";
export { goldenWorldFactsData, readWorldFactsData, type FactsTable } from "./world-facts-data.ts";
export { exportHistoryFactsData, goldenHistoryFactsData, readHistoryFactsData, HistoryFactsDataError, type HistoryFactsDataFile } from "./history-facts-data.ts";
export { legalReplies } from "./reply-model.ts";
export {
  evaluateHypothetical,
  HYPOTHETICAL_BATTLE_FORMAT,
  HYPOTHETICAL_ENGINE_PURPOSE,
  HypotheticalError,
  HypotheticalFeatureError,
  hypotheticalCandidates,
  hypotheticalEngineSeed,
  hypotheticalRequest,
  type HypotheticalCandidate,
  type HypotheticalRequest,
  startHypothetical,
  type HypotheticalChannel,
  type HypotheticalObservation,
  type HypotheticalPreview,
  type HypotheticalStartInput,
  type HypotheticalTurn,
  type PreviewSolveInput,
  MAX_ROLLOUT_STEPS,
  type RolloutChoose,
} from "./hypothetical-preview.ts";
export {
  BACK_DRAW_PURPOSE,
  backDraw,
  buildPayoffTable,
  PAYOFF_LEAF_FORMAT,
  PayoffError,
  selectOwn,
  strategiesOf,
  type OwnRule,
  type PayoffClient,
  type PayoffConfig,
  type PayoffCounts,
  type PayoffInput,
  type PayoffLeaf,
  type PayoffTable,
  type PayoffWorld,
  type Strategy as PreviewStrategy,
} from "./preview-payoff.ts";
export {
  drawFromMixture,
  FALLBACK_REASONS as PREVIEW_SOLVE_FALLBACK_REASONS,
  type FallbackReason as PreviewSolveFallbackReason,
  PREVIEW_SOLVE_PURPOSE,
  PREVIEW_SOLVE_WORLDS_PURPOSE,
  previewSolveActor,
  previewSolveBudgetMs,
  type PreviewSolveActor,
  type PreviewSolveActorOptions,
  type PreviewSolveCounts,
  PreviewSolveError,
  type PreviewSolvePolicyResult,
  previewSolvePolicy,
  type PreviewSolveReport,
  type PreviewSolveSetup,
  previewSolveSetup,
  previewSolveStream,
  previewSolveU,
  type PreviewSolverKind,
  type PreviewSolverPort,
  type PreviewTeamPort,
  solvePreview,
  type Solved as PreviewSolved,
  type SolvedDecision as PreviewSolvedDecision,
  type SolveDeps as PreviewSolveDeps,
} from "./preview-solve.ts";
export { readPreviewChannel, startPreviewWorlds } from "./preview-worlds.ts";
export { type BeliefFeaturesContext, BELIEF_REFUSAL_CODES, type BeliefMoveInclusion, type BeliefMoveInclusions, type BeliefRefusalCode, type BeliefThreatsPort, type BeliefFeaturesFactory, type BeliefFeaturesFactoryContext, type BeliefEvidenceMode, BELIEF_EVIDENCE_MODES, type BeliefFeaturesPort, BeliefFeaturesError, createSheetBuilder, SHEET_FEATURE_SET, SheetInputError, SheetTotals, sheetForChannel, sheetStatement, type SheetBuilder, type SheetCounts, type SheetInput, type SheetKValues, type SheetSetup } from "./belief-features.ts";
export { OpponentSheetError, opponentSheetProblem, readOpponentSheet } from "./opponent-sheet.ts";
export { ENGINE_SHEET_FEATURE_SET, ENGINE_SHEET_HASH, engineSheetHashOf, engineSheetOf, REVEALED_ONLY_FEATURE_SET, REVEALED_ONLY_FORMAT, REVEALED_ONLY_HASH, revealedOnlySheet, SHEET_BUILDERS_FORMAT, SheetBuildError, sheetFromChannel, sheetSourceFits, sheetWithBrought } from "./sheet-builders.ts";
export { type SheetByOpponent, sheetCountsByOpponent, teamIsPrivate } from "./sheet-by-opponent.ts";
export { MAX_REFUSED_PPM, refusedSharePpm, sheetCountsProblem, sheetCountsValid, sumSheetCounts } from "./sheet-counts.ts";
export * from "./s0-measures.ts";
export { type CostComponent, type CostSink, COST_COMPONENTS } from "./search-cost.ts";
// The differential harness's engine side and what its composition root reads (ADR-030 groundwork G1, #1461).
export { type ProbeBackend, type ProbeBackendOptions, probeBackend, type QueryFacts, type QueryMon, queryFacts } from "./differential-probe.ts";
export { NO_ABILITY } from "./mechanics-damage.ts";
export { batchOf, type BatchRunner, driveSync, type Gen, type ProbeCall, type Settled } from "./probe-batch.ts";
export { buildFeaturesG } from "./feature-build.ts";
export { compareSidecarRows, readFeatureRows, type RowsEpisode, type SidecarRowsDifference, type SidecarRowsReport } from "./feature-recompute.ts";
export { batchRunnerOf, FEATURE_SET_OUTCOME } from "./candidate-features.ts";
export { loadRandomCorpus, RANDOM_DIR, RANDOM_MAX_TURNS, type RandomBattleFile, UNAVAILABLE_DIR } from "./random-corpus.ts";
export { loadOutcomeConfig, outcomeConfigHash } from "./outcome-config.ts";
export { withMoveOutcome } from "./mechanics-config.ts";
export { GOLDEN_FORMAT, goldenTeamVocabulary } from "./golden.ts";
export { teamFixtures, TeamFixturesError, type TeamFixtures } from "./team-fixtures.ts";
export { sampleTarget } from "./inference-divergence.ts";
export { SheetClock, type SheetFigures } from "./sheet-clock.ts";
// The battle-level differential's engine side (ADR-030 groundwork G2, ADR-028 section 5 F0, #1462): the forced-draw trace
// recorder on the unmodified engine, the Showdown battle backend that replays a trace with its draws forced, the committed
// battles. Read by the composition root's differential-battle files only (battle-trace-isolation.test.ts).
export { recordBattleTrace, TRACE_FORMAT, TraceRecordError, type TraceSpec } from "./battle-trace.ts";
export { REPLAY_FORMAT, showdownBattleBackend, type ShowdownBattleBackend } from "./battle-replay.ts";
export { type CommittedBattle, committedBattles, SINGLE_BATTLES } from "./battle-trace-corpus.ts";
export { PINNED_NINJASK_COMMIT } from "./ninjask-pin.ts";
export { battleLedgerSuffix, KERNEL_LEDGER_SUFFIX, NATIVE_BATTLE_LEDGER, NATIVE_BATTLE_LEDGER_SUFFIX, NATIVE_LEDGER_SUFFIX, nativeLedgerPath, type NativeLedgerFile } from "./native-ledger-names.ts";
export { nativeAbstained, nativeCase, nativeOutcomeCases, NativeAbstain, type NativeCounts, nativeProbeBackend, type NativeProbeBackend, NativeProbeBackendError, type NativeProbeBackendOptions, NATIVE_PROBE_FORMAT } from "./native-probe-backend.ts";
export { nativeBatchRunnerOf, type NativeRowCounts } from "./native-probe-rows.ts";
export { CHILD_ENV_ALLOWLIST, minimalEnv, type NativeProbeCommand, NativeProbeError, NativeProbeProcess } from "./native-probe-process.ts";
export { hasHistory, type NativeOutcome, NativeProtocolError, wireQuery, type WireQuery, type WireSet, wireSet } from "./native-probe-wire.ts";
export { exportFormTable, FORM_TABLE_FILE, type FormTable, FormTableError, readFormTable } from "./form-table.ts";
export { type GamePlan, type GenerationOptions, type GenerationResult, type NativeKept, type NativePlay, type NativeTools, type PlayedEntry, playEntries, trainingTeamPool, type TrainingPool, writeGeneration } from "./league-generation.ts";
export { readShardFile, writeShardFile } from "./shard-process.ts";
// The pinned probe as a line service and the games recorder behind the native damage-aware seat's equality tests and admission (ADR-032 L4b-2b-ii, #1588).
export { failureReply, type ProbeServiceOptions, type Reply as ProbeReply, replyTo, serveLine, slimReply } from "./probe-service.ts";
export { type GameDecision, type GameSpec, type GamesRecord, newRecordedInto, playRecorded, type RecordedGame, type RecordedInto, type RecorderContext, recordedTables } from "./damage-aware-games.ts";
export { supersededRecords } from "./superseded-records.ts";
export { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, ACTIVE_REGULATION, ActiveRegulationError, parseActiveRegulation, readActiveRegulation, type ActiveRegulation } from "./active-regulation.ts";
export { ActiveSampleError, activeFormatSample, FORMAT_BOUND_KEYS } from "./active-sample.ts";
export { loadSampleEngine } from "./sample-engine.ts";
export { sampleFormat } from "./sample-format.ts";
export { loadUnsupportedSet, readUnsupportedSet, restrictVocabulary, UNSUPPORTED_SET_FILE, UnsupportedSetError, type UnsupportedSet } from "./unsupported-set.ts";
// Start-up phase marks of a process, read back by the M-C window's launcher (`team-dataset/src/throughput/startup.ts`).
export { PHASE_LOG_ENV, phased, phasedAsync, recordPhase, recordStarted, startPhase, startWhole } from "./phase-log.ts";
