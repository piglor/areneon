// THROWAWAY DIAGNOSIS, never for main. With ARENEON_AUDIT_DUMP=DIR a played input that differs from its recomputation is written down in DIR and the
// writers go on, so that every such decision of the attempt is found; the attempt then ends as a whole. One file for a seat's Episode, for the first
// MOST of them; all are counted in `differences.jsonl`. Synthetic games only (the writer refuses others), no network and no probability of one.
import { appendFileSync, copyFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type Json, jcs } from "./canonical-json.ts";
import { enumerateCandidates } from "./choices.ts";
import type { Episode } from "./episode.ts";
import { decodeRequestShared } from "./request-shared.ts";
import type { NativeGameRecord } from "./native-episode.ts";
import type { AuditDigest, AuditExtras, AuditSheet } from "./native-rows.ts";
import { nodeSha256 } from "./player-channel.ts";
import type { Player } from "./runner.ts";
import { buildSheets, type SheetTask } from "./training-loader.ts";
import type { SheetSetup } from "./belief-features.ts";
import { episodeWaiting, withTakenSlots } from "./waiting-switches.ts";

const MOST = 60;
let kept = 0;
let seen = 0;

export const auditDump = (): string | undefined => {
  const dir = process.env.ARENEON_AUDIT_DUMP;
  return dir === undefined || dir === "" ? undefined : dir;
};
export const differencesSeen = (): number => seen;

const hashOf = async (value: unknown): Promise<string> => nodeSha256(new TextEncoder().encode(jcs(value as Json)));

interface Seen {
  dir: string;
  record: NativeGameRecord;
  player: Player;
  episode: Episode;
  observations: readonly { identity: { request_seq: number } }[];
  blocks: readonly AuditSheet[] | undefined;
}

async function put(at: Seen, comparison: "sheet_block_hash" | "tensor_digest", decisions: Record<string, unknown>[], more: Record<string, unknown>): Promise<void> {
  seen += decisions.length;
  mkdirSync(at.dir, { recursive: true });
  const { plan_index, seed, attempt, ledger_hash } = at.record;
  const where = { comparison, wave, plan_index, attempt, player: at.player, ledger_hash };
  for (const decision of decisions) appendFileSync(join(at.dir, "differences.jsonl"), `${JSON.stringify({ ...where, ...decision })}\n`);
  if (kept++ >= MOST) return;
  writeFileSync(join(at.dir, `${comparison}-${wave}-${String(plan_index)}-${at.player}.json`), JSON.stringify({ ...where, seed, decisions, ...more, record: at.record, episode: at.episode }));
}

let wave = "none";

/** What each worker was asked to play and its encoder's configuration, so that its games can be played again. Synthetic teams; it stays on the machine. */
export function dumpRequest(shares: readonly { generation: number; attempt: number }[], service_directory: string): void {
  const [dir, first] = [auditDump(), shares[0]];
  if (dir === undefined || first === undefined) return;
  wave = `g${String(first.generation)}-a${String(first.attempt)}`;
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, `request-${wave}.json`), JSON.stringify(shares));
  copyFileSync(join(service_directory, "encoder-config.json"), join(dir, "encoder-config.json"));
}

const REQUEST = "|request|";

type Shown = Parameters<AuditDigest>[0];

/** The decision as the digest service is asked about it (`auditQuery` of the team dataset): the seat's own view and nothing else. */
function queryOf(observation: Shown, { opponent_sheet, waiting_switches }: AuditExtras): Record<string, unknown> {
  const request = decodeRequestShared((observation.log[observation.log.length - 1] as string).slice(REQUEST.length));
  const candidates = enumerateCandidates(withTakenSlots(request, waiting_switches)).candidates.map(({ choice, pending }) => ({ choice, pending }));
  return { observation: { kind: observation.kind, player: observation.player, log: [...observation.log], team: { team: [...observation.team.team] } }, candidates, ...(opponent_sheet === undefined ? {} : { opponent_sheet }) };
}

/** One line for each seat of each game: which candidate each choice was (`[request_seq, index, candidates]`) and the digests it was played with. */
export function dumpPlayed({ dir, record, player, episode, observations, blocks }: Omit<Seen, "blocks" | "observations"> & { blocks?: readonly AuditSheet[] | undefined; observations: readonly { identity: { request_seq: number }; log: readonly string[] }[] }): void {
  const waiting = episodeWaiting(episode);
  const listed = new Map(observations.map(({ identity: { request_seq: seq }, log }) => {
    const request = decodeRequestShared((log[log.length - 1] as string).slice(REQUEST.length));
    return [seq, enumerateCandidates(withTakenSlots(request, waiting.get(seq))).candidates.map(({ choice }) => choice)];
  }));
  const picks = record.choices.filter((c) => c.player === player).map(({ request_seq: seq, choice }) => [seq, listed.get(seq)?.indexOf(choice) ?? -1, listed.get(seq)?.length ?? 0]);
  const digests = record.decisions.filter((d) => d.player === player).map((d) => [d.request_seq, d.tensor_sha256, d.sheet_sha256 ?? null]);
  mkdirSync(dir, { recursive: true });
  const { plan_index, request_hashes } = record;
  for (const [index, { identity }] of observations.entries()) {
    if (blocks?.[index]?.slots.every((slot) => slot.brought_source === "unknown") === true) appendFileSync(join(dir, "refused.jsonl"), `${JSON.stringify([plan_index, player, identity.request_seq])}\n`);
  }
  appendFileSync(join(dir, `played-${wave}.jsonl`), `${JSON.stringify({ plan_index, player, picks, digests, request_hashes: request_hashes[player] })}\n`);
}

/** Every decision whose block is not the one it was played over; `again` and `alone` say whether this side's own answer moves when it is asked again. */
export async function dumpSheets(at: Seen & { blocks: readonly AuditSheet[] }, setup: SheetSetup, task: SheetTask): Promise<boolean> {
  const played = new Map(at.record.decisions.filter((d) => d.player === at.player).map((d) => [d.request_seq, d.sheet_sha256]));
  const again = buildSheets(setup, task).blocks;
  const decisions: Record<string, unknown>[] = [];
  const blocks: Record<string, unknown>[] = [];
  const queries: Record<string, unknown>[] = [];
  for (const [index, { identity }] of at.observations.entries()) {
    const recomputed = at.blocks[index] === undefined ? null : await hashOf(at.blocks[index]);
    const own = played.get(identity.request_seq) ?? null;
    if (own === recomputed) continue;
    // the same decision by a builder that has seen none before it
    const alone = buildSheets(setup, { ...task, ends: [task.ends[index] as number] }).blocks[0];
    decisions.push({ index, request_seq: identity.request_seq, played: own, recomputed, again: await hashOf(again[index]), alone: await hashOf(alone) });
    blocks.push({ index, recomputed: at.blocks[index], alone, before: at.blocks[index - 1] ?? null });
    if (at.blocks[index] !== undefined) queries.push(queryOf(at.observations[index] as Shown, { opponent_sheet: at.blocks[index] }));
  }
  if (decisions.length === 0) return false;
  await put(at, "sheet_block_hash", decisions, { blocks: blocks.slice(0, 3), queries: queries.slice(0, 3) });
  return true;
}

/** Every decision whose tensors are not the ones it was played with, asked a second time as well. */
export async function dumpTensors(at: Seen, digest: AuditDigest, mismatched: readonly number[]): Promise<void> {
  const played = new Map(at.record.decisions.filter((d) => d.player === at.player).map((d) => [d.request_seq, d.tensor_sha256]));
  const waiting = episodeWaiting(at.episode);
  const decisions: Record<string, unknown>[] = [];
  const queries: Record<string, unknown>[] = [];
  for (const [index, observation] of at.observations.entries()) {
    const seq = observation.identity.request_seq;
    if (!mismatched.includes(seq)) continue;
    const [opponent_sheet, waiting_switches] = [at.blocks?.[index], waiting.get(seq)];
    const extras: AuditExtras = { ...(opponent_sheet === undefined ? {} : { opponent_sheet }), ...(waiting_switches === undefined ? {} : { waiting_switches }) };
    decisions.push({ index, request_seq: seq, played: played.get(seq) ?? null, again: await digest(observation as Shown, extras) });
    queries.push(queryOf(observation as Shown, extras));
  }
  await put(at, "tensor_digest", decisions, { queries: queries.slice(0, 3) });
}
