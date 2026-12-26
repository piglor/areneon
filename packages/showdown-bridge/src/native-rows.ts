// The rows sidecar and the tensor audit of a natively played game (ADR-032 sections 5.4 and 6, step L4).
//
// The native loop records, per policy decision, the feature rows it built at play time and the SHA-256 of the
// encoder tensors it fed the network. Here the rows become the Episode's `<episode hash>.rows.json` (the very file
// `writePlayRows` writes, so the stream writer reads it unchanged), and the digests are held against the ones the
// writers recompute from the written Episode, which holds only the player's own channel.
import type { TrainingExample } from "@areneon/schema/types/v1/training-example.ts";
import type { FeatureConfigs } from "./candidate-features.ts";
import { type Json, jcs } from "./canonical-json.ts";
import type { Engine } from "./engine.ts";
import type { Episode } from "./episode.ts";
import { decisionObservations } from "./episode-io.ts";
import type { AnyCandidateFeatures } from "./feature-build.ts";
import { writePlayRows } from "./feature-recompute.ts";
import { NativeRecordError, type NativeGameRecord } from "./native-episode.ts";
import { nodeSha256 } from "./player-channel.ts";
import type { Player } from "./runner.ts";
import { episodeWaiting } from "./waiting-switches.ts";

/** The rows of one seat's decisions by request number; a decision without rows (a pair with no feature set) is left out. */
export function nativePlayRows(record: NativeGameRecord, player: Player): Map<number, AnyCandidateFeatures> {
  const seen = new Set<number>();
  const rows = new Map<number, AnyCandidateFeatures>();
  for (const decision of record.decisions) {
    if (decision.player !== player) continue;
    if (seen.has(decision.request_seq)) throw new NativeRecordError("bad_decision");
    seen.add(decision.request_seq);
    if (decision.rows != null) rows.set(decision.request_seq, decision.rows as unknown as AnyCandidateFeatures);
  }
  return rows;
}

/** Leave the play-time rows of `player`'s Episode in `dir`; false (nothing written) when any decision lacks rows of the set. */
export async function writeNativeRows(
  context: { engine: Engine; configs: FeatureConfigs },
  record: NativeGameRecord,
  player: Player,
  episode: Episode,
  hash: string,
  dir: string,
  observed?: Awaited<ReturnType<typeof decisionObservations>>,
): Promise<boolean> {
  if (episode.player !== player) throw new NativeRecordError("bad_decision");
  return writePlayRows(context, episode, hash, nativePlayRows(record, player), dir, observed);
}

/** An opponent sheet block as the audit's query carries it. */
export type AuditSheet = NonNullable<TrainingExample["opponent_sheet"]>;

/** What an audited decision's query carries beside the observation, for an encoder that reads it. */
export interface AuditExtras {
  opponent_sheet?: AuditSheet;
  /** The feature rows the decision was played with, from the record: the digest shows they are what the network was fed, not that they are right. */
  candidate_features?: AnyCandidateFeatures;
  /** The slots the seat's own waiting switches take at this decision: its candidates leave them out. */
  waiting_switches?: readonly number[];
}

/** The writers' recomputation of a decision's tensor digest, over the seat's observation and what else the encoder reads. */
export type AuditDigest = (observation: Awaited<ReturnType<typeof decisionObservations>>[number], extras?: AuditExtras) => Promise<string>;

/**
 * The decisions (`request_seq`) whose block, recomputed from the written Episode, is not byte for byte the one they were played over: the
 * record names each played block by the SHA-256 of its JCS. A decision the record does not hold, or holds with no such hash, or has no
 * recomputed block is one of them.
 */
export async function differingSheets(record: NativeGameRecord, player: Player, observations: Awaited<ReturnType<typeof decisionObservations>>, sheets: readonly AuditSheet[]): Promise<number[]> {
  const played = new Map(record.decisions.filter((d) => d.player === player).map((d) => [d.request_seq, d.sheet_sha256]));
  if (sheets.length > observations.length) throw new NativeRecordError("bad_decision");
  const differing: number[] = [];
  for (const [index, { identity }] of observations.entries()) {
    const sheet = sheets[index];
    if (sheet === undefined || played.get(identity.request_seq) !== (await nodeSha256(new TextEncoder().encode(jcs(sheet as unknown as Json))))) differing.push(identity.request_seq);
  }
  return differing;
}

export interface TensorAudit {
  checked: number;
  /** Request numbers whose recorded digest is not the recomputed one, or that the record has no decision for. */
  mismatched: number[];
}

/**
 * Compare, per decision of the Episode, the digest the loop recorded with `digest(observation)`, the writers' recomputation
 * of the unpadded `EncodedQuery` digest (the Python `Encoder.encode`, behind this port). Any mismatch fails the attempt.
 * `sheets` are the opponent sheet blocks recomputed from the same Episode, one per decision, for a run whose encoder reads them. A decision the record
 * holds feature rows for is encoded over those rows: whether the rows are right is the rows shadow's to show, which recomputes a sample with the pinned probe.
 */
export async function auditNativeTensors(
  record: NativeGameRecord,
  player: Player,
  episode: Episode,
  digest: AuditDigest,
  known?: Awaited<ReturnType<typeof decisionObservations>>,
  sheets?: readonly AuditSheet[],
): Promise<TensorAudit> {
  if (episode.player !== player) throw new NativeRecordError("bad_decision");
  const recorded = new Map<number, string>();
  const rows = nativePlayRows(record, player);
  for (const d of record.decisions) {
    if (d.player !== player) continue;
    if (recorded.has(d.request_seq)) throw new NativeRecordError("bad_decision");
    recorded.set(d.request_seq, d.tensor_sha256);
  }
  const observations = known ?? (await decisionObservations(episode));
  // A recorded decision the Episode has no observation for was never compared: a full audit would pass without it, so the record is refused.
  const observed = new Set(observations.map((o) => o.identity.request_seq));
  for (const seq of recorded.keys()) if (!observed.has(seq)) throw new NativeRecordError("bad_decision");
  const waiting = episodeWaiting(episode);
  const mismatched: number[] = [];
  for (const [index, observation] of observations.entries()) {
    const seq = observation.identity.request_seq;
    const [opponent_sheet, candidate_features, waiting_switches] = [sheets?.[index], rows.get(seq), waiting.get(seq)];
    const extras: AuditExtras = { ...(opponent_sheet === undefined ? {} : { opponent_sheet }), ...(candidate_features === undefined ? {} : { candidate_features }), ...(waiting_switches === undefined ? {} : { waiting_switches }) };
    if (recorded.get(seq) !== (await digest(observation, extras))) mismatched.push(seq);
  }
  return { checked: observations.length, mismatched };
}
