// The native engine's verdict on every team of a pool, asked once and shared by the processes of one campaign. Asking takes a battle start per
// team, more than a minute for a dataset of 20,000, and the answer depends on nothing but the teams, the two engines and the server between them.
//
// The file names all of these. A process that is given the file works them out for itself and takes the verdict only when every one is the same;
// it never asks the engine instead, so a stale or damaged file stops it. The ledger and the result of a check take no such file: they ask the
// engine again. A wrong "not refused" also shows in the battle, where the engine's refusal counts as a difference.
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { type Json, sha256Jcs } from "@areneon/differential";
import type { NativeRefusal } from "./native-campaign-refusal.ts";

const REFUSED_TEAMS_FORMAT = "refused-teams/1";

/** Everything the verdict depends on. */
export interface RefusalBasis {
  /** The pinned Showdown, which judges each team when its battle starts. */
  showdown_commit: string;
  fork_commit: string;
  /** The hash of the native module and its data, as built. */
  native_sha256: string;
  /** The hash of the server program through which the module is asked. */
  server_sha256: string;
  format_id: string;
  dataset_hash: string;
  /** The hash of the pool's teams in their order, before any is left out. */
  pool_hash: string;
}

export class RefusedTeamsError extends Error {
  override name = "RefusedTeamsError";
}

/** Write the verdict (one per team of the pool, in its order) whole or not at all. */
export function writeRefusedTeams(path: string, basis: RefusalBasis, verdicts: readonly (NativeRefusal | null)[]): void {
  const refused = verdicts.flatMap((v, team) => (v === null ? [] : [{ team, kind: v.kind, id: v.id }]));
  const body = { format: REFUSED_TEAMS_FORMAT, basis: { ...basis }, teams: verdicts.length, refused };
  mkdirSync(dirname(path), { recursive: true });
  const partial = `${path}.${process.pid}.partial`;
  writeFileSync(partial, `${JSON.stringify({ ...body, sha256: sha256Jcs(body as unknown as Json) })}\n`);
  renameSync(partial, path);
}

/** The verdict in `path`, one entry per team; an error unless it is whole and was made on exactly this basis for this many teams. */
export function readRefusedTeams(path: string, basis: RefusalBasis, teams: number): (NativeRefusal | null)[] {
  let found: { format?: unknown; basis?: Record<string, unknown>; teams?: unknown; refused?: { team: number; kind: NativeRefusal["kind"]; id: string }[]; sha256?: unknown } | null;
  try {
    found = JSON.parse(readFileSync(path, "utf8")) as typeof found;
  } catch {
    throw new RefusedTeamsError("the file of refused teams is missing or cannot be read");
  }
  if (typeof found !== "object" || found === null || found.format !== REFUSED_TEAMS_FORMAT) throw new RefusedTeamsError(`the file of refused teams is not of the format ${REFUSED_TEAMS_FORMAT}`);
  const { sha256, ...body } = found;
  if (sha256 !== sha256Jcs(body as unknown as Json)) throw new RefusedTeamsError("the file of refused teams is damaged: its hash is another");
  const expected = Object.entries(basis);
  const other = expected.find(([name, value]) => found.basis?.[name] !== value)?.[0];
  if (other !== undefined) throw new RefusedTeamsError(`the file of refused teams was made with another ${other}`);
  if (Object.keys(found.basis ?? {}).length !== expected.length || found.teams !== teams) throw new RefusedTeamsError("the file of refused teams was made for another pool or basis");
  if (!Array.isArray(found.refused) || !found.refused.every((r) => Number.isInteger(r.team) && r.team >= 0 && r.team < teams)) throw new RefusedTeamsError("the file of refused teams names a team that the pool does not have");
  const out: (NativeRefusal | null)[] = Array.from({ length: teams }, () => null);
  for (const { team, kind, id } of found.refused) out[team] = { kind, id, entity: `${kind}:${id}` };
  return out;
}
