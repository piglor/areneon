// The floor of a sampled tensor audit (ADR-032 section 5.4): at least the larger of 5% of the auditable decisions and 1,024 of them (all of them when there are
// fewer) are compared. The sample is chosen by game before anything is played, and how many decisions a game holds is known only afterwards, so a generation with
// few or short native games can fall under the floor. What is missing is then audited here, seat by seat in plan order, before the attempt can commit: from the
// written Episodes, against the digests the loop recorded, exactly as the writers audit. The plan is a function of the run's seed, so the same games are added on
// every run of it.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { auditDump, auditNativeTensors, decisionObservations, differencesSeen, dumpTensors, episodeSheets, type NativeAttemptResult, NativeAuditError, type NativeForfeit, type NativeGameRecord, type NativeSkip, type NativeWriterOptions, readEpisode, type TrainingPool, type WrittenSeat, type SheetSetup } from "@areneon/showdown-bridge";

/** The decisions a sampled audit compares at least, of `eligible` auditable ones. */
export const auditFloor = (eligible: number): number => Math.min(eligible, Math.max(Math.ceil(eligible / 20), 1024));

/** What a sampled audit had to compare and what it did, outside every hash. */
export interface AuditFloorSeen {
  /** The decisions of the native games' audited seats. */
  eligible: number;
  /** The floor for that many. */
  required: number;
  /** The decisions the sample itself compared; the rest up to `required` were added here. */
  sampled: number;
}

type Recorded = NativeGameRecord["decisions"];

/** The records of a play as they pass, with each game's recorded digests kept in `into` (a digest per decision; never the channels). */
export async function* keepingDigests<T extends NativeGameRecord | NativeForfeit | NativeSkip>(played: AsyncIterable<T>, into: Map<number, Recorded>): AsyncGenerator<T> {
  for await (const one of played) {
    if ("decisions" in one) into.set(one.plan_index, one.decisions);
    yield one;
  }
}

export interface AuditFloorInput {
  written: NativeAttemptResult;
  recorded: ReadonlyMap<number, Recorded>;
  stride: number;
  seat: (side: string) => boolean;
  digest: NonNullable<NativeWriterOptions["audit"]>;
  episodes_dir: string;
  known_synthetic: TrainingPool["known_synthetic"];
  /** The opponent sheet the run's pair reads: a seat that read one was played over its blocks, so its audit asks with them, as the writers' does. */
  sheet?: { setup: SheetSetup; formats?: readonly string[] };
  floor?: (eligible: number) => number;
}

/** Audits further seats until the floor holds; the counts and the milliseconds that building their sheet blocks a second time took, or a `NativeAuditError` for a digest that differs. */
export async function auditToFloor(input: AuditFloorInput): Promise<AuditFloorSeen & { checked: number; sheet_ms: number }> {
  const seats = [...input.written.games]
    .sort((a, b) => a.plan_index - b.plan_index)
    .flatMap(({ plan_index, stored, seats: kept }) => (kept as WrittenSeat[]).filter((_seat, index) => input.seat((stored[index] as (typeof stored)[number]).behaviour_policy_id)).map((seat) => ({ plan_index, seat })));
  const eligible = seats.reduce((sum, { seat }) => sum + seat.decisions.length, 0);
  const required = (input.floor ?? auditFloor)(eligible);
  const sampled = input.written.audit.checked;
  let checked = sampled;
  let sheetMs = 0;
  for (const { plan_index, seat } of seats) {
    if (checked >= required) break;
    if (plan_index % input.stride === 0) continue; // the writers audited it
    const episode = await readEpisode(JSON.parse(readFileSync(join(input.episodes_dir, `${seat.hash}.json`), "utf8")), { known_synthetic: input.known_synthetic });
    const observed = await decisionObservations(episode);
    const began = performance.now();
    const sheets = seat.sheet === undefined || input.sheet === undefined ? undefined : episodeSheets(episode, seat.hash, input.sheet.setup, input.sheet.formats, observed);
    if (sheets !== undefined) sheetMs += performance.now() - began;
    const result = await auditNativeTensors({ decisions: input.recorded.get(plan_index) } as unknown as NativeGameRecord, seat.player, episode, input.digest, observed, sheets?.blocks);
    checked += result.checked;
    if (result.mismatched.length > 0) {
      const dir = auditDump();
      if (dir === undefined) throw new NativeAuditError({ comparison: "tensor_digest", plan_index, player: seat.player, request_seqs: result.mismatched });
      const record = { plan_index, attempt: 0, ledger_hash: "audit-floor", seed: "", decisions: input.recorded.get(plan_index) } as unknown as NativeGameRecord;
      await dumpTensors({ dir, record, player: seat.player, episode, observations: observed, blocks: sheets?.blocks }, input.digest, result.mismatched);
    }
  }
  if (auditDump() !== undefined && differencesSeen() > 0) throw new Error(`audit diagnosis: ${String(differencesSeen())} played inputs differ from their recomputation`);
  return { eligible, required, sampled, checked, sheet_ms: sheetMs };
}
