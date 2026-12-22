// The engine-free core of the differential harness (ADR-030 groundwork G1): the backend port, the byte comparison, the corpus
// tallies, the admission ledger (`BackendAdmission`) and its reader, the fresh-corpus rule, the shadow sampler and the report.
// The pinned engine reaches it only through a level adapter and an oracle backend that the bridge declares structurally and a
// composition root (packages/team-dataset) joins; this package imports no engine, bridge or network module.
export type { Json } from "./canonical.ts";
export { CanonicalError, jcs } from "./canonical.ts";
export { key64, sha256Jcs } from "./hash.ts";
export type { Backend, Level, Settled } from "./backend.ts";
export { compareBatch, compareItem, firstDifference, HarnessError } from "./compare.ts";
export type { BatchComparison, Difference, DifferenceReason, ItemResult } from "./compare.ts";
export { addBatch, addItem, contentHash, newTally, pairKey, TallyError, tallyHash } from "./tally.ts";
export type { CorpusKind, CorpusSpec, CorpusTally, EntityTally, PairTally } from "./tally.ts";
export { runCorpus, RunError } from "./harness.ts";
export {
  ADMISSION_RULE,
  AdmissionError,
  admissionHash,
  admissionRouter,
  admits,
  admitsPair,
  buildLedger,
  checkRouting,
  freshExercisedOf,
  evidenceHolds,
  FRESH_PURPOSE,
  freshCorpus,
  freshCorpusId,
  freshSeed,
  frequent,
  AUDITS_REQUIRED,
  FRESH_BATTLES,
  MIN_FRESH_ITEMS,
  N_EXERCISED,
  N_PAIR,
  PAIR_ODDS,
  readBackendAdmission,
  verifyLedger,
  withCorpus,
} from "./admission.ts";
export type { BackendAdmission, BackendIdentity, LedgerInput, Refusal, RoutingEvidence, RoutingPolicy } from "./admission.ts";
export { admissionLines, readAdmissionLines } from "./admission-lines.ts";
export { LEVEL_1_RULE, LEVEL_2_RULE, SHADOW_PURPOSE, ShadowDivergence, shadowCheck, shadowKey, shadowSample, shadowSize } from "./shadow.ts";
export type { SizeRule } from "./shadow.ts";
export { EntityError, mechanicsEntities, mechanicsExercised, mechanicsLevel } from "./mechanics-level.ts";
export type { MechanicsDescriptor, MechanicsFacts, MonFacts } from "./mechanics-level.ts";
export { differentialReport, HARNESS_FORMAT, LISTED_DIFFERENCES, renderReport } from "./report.ts";
export type { CorpusSummary, DifferentialReport, EntitySummary } from "./report.ts";

export { type BackendEvent, BackendEventError, backendEventLogText, checkClearHeads, GENESIS as BACKEND_EVENT_GENESIS, lineHash as backendEventHash, logHead as backendEventHead, readBackendEventLog, readBackendEvents, unclearedTaints } from "./backend-event.ts";
export { MAX_LISTED_DIFFERENCES, type NativeCheckResult, NativeCheckResultError, nativeCheckResultText, readNativeCheckResult, readNativeCheckResultText } from "./native-check-result.ts";
export { checkRoutingForm, readRoutingForm, routingForm, routingFormLines, routingView } from "./routing-form.ts";
export type { RoutingCorpus, RoutingEntity, RoutingForm, RoutingView } from "./routing-form.ts";
