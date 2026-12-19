// The teams the native engine refuses (the engine's own typed refusal, not a list in this repository): a campaign's pool leaves them out,
// counts them with their entity reasons, and the ledger re-derives the same set, so a refused team never reaches native play.
// The engine refuses a team that holds an ability or an item it does not simulate with a message that starts `unsupported <kind> <id> (`;
// anything else that starts `unsupported` is a shape this reader does not know and is refused, never read as "not refused".
import type { BattleBackend, BattleStartInput } from "@areneon/differential/battle";
import { ACTIVE_FORMAT, type GenerationTeamPool, syntheticTeamHashes } from "@areneon/showdown-bridge";

export class RefusalError extends Error {
  override name = "RefusalError";
}

/** The first thing the engine does not simulate in a team: an entity id as the ledger names it (`item:mirrorherb`). */
export interface NativeRefusal {
  kind: "ability" | "item";
  id: string;
  entity: string;
}

/** What a pool lost to the engine's refusals: how many teams, and per entity how many (sorted by entity). */
export interface RefusedSummary {
  teams: number;
  entities: { entity: string; teams: number }[];
}

const REFUSAL = /unsupported (ability|item) ([a-z0-9]+) \(/;
/** A fixed valid seed: the check starts a battle and drops it, so nothing of it is read. */
const SEED = `sodium,${"0".repeat(32)}`;

/** The refusal an error carries, `undefined` when it is no refusal of a team; an `unsupported` message of another shape is an error. */
export function parseRefusal(error: unknown): NativeRefusal | undefined {
  const text = error instanceof Error ? error.message : String(error);
  if (!text.includes("unsupported")) return undefined;
  const match = REFUSAL.exec(text);
  if (match === null) throw new RefusalError("the native engine refused a team in a form this reader does not know");
  return { kind: match[1] as "ability" | "item", id: match[2] as string, entity: `${match[1]}:${match[2]}` };
}

/**
 * Ask the engine, team by team, whether it refuses to play it: a battle of the team against itself is started and dropped. An error that is
 * not a refusal of a team stops the check (it is not read as "accepted").
 */
export function refusalsOf(backend: BattleBackend, teams: readonly GenerationTeamPool["teams"][number][], batch = 64): (NativeRefusal | null)[] {
  const out: (NativeRefusal | null)[] = [];
  for (let first = 0; first < teams.length; first += batch) {
    const slice = teams.slice(first, first + batch);
    const inputs = slice.map((team, i): BattleStartInput => ({ battle_id: `refusal-check/${first + i}`, format_id: ACTIVE_FORMAT, seed: SEED, teams: { p1: structuredClone(team) as never, p2: structuredClone(team) as never }, draws: [] }));
    const results = backend.start(inputs);
    if (results.length !== slice.length) throw new RefusalError("the native engine answered the refusal check with another number of outcomes than teams");
    const handles: string[] = [];
    for (const result of results) {
      if (result.ok) {
        handles.push(result.result.handle);
        out.push(null);
        continue;
      }
      const refusal = parseRefusal(result.error);
      if (refusal === undefined) throw result.error instanceof Error ? result.error : new RefusalError("the native engine failed the refusal check");
      out.push(refusal);
    }
    backend.release(handles);
  }
  return out;
}

/** The pool without the refused teams (order kept, so an index still names the same team on every machine) and what was left out (`undefined` when nothing was). */
export function filterRefused(pool: GenerationTeamPool, refusals: readonly (NativeRefusal | null)[]): { pool: GenerationTeamPool; refused?: RefusedSummary } {
  if (refusals.length !== pool.hashes.length) throw new RefusalError("one refusal verdict per team of the pool");
  if (pool.private !== undefined) throw new RefusalError("a pool with a private component is never checked here");
  const kept = pool.hashes.flatMap((_, i) => (refusals[i] === null ? [i] : []));
  if (kept.length === pool.hashes.length) return { pool };
  if (kept.length === 0) throw new RefusalError("the engine refuses every team of the pool");
  const counts = new Map<string, number>();
  for (const r of refusals) if (r !== null) counts.set(r.entity, (counts.get(r.entity) ?? 0) + 1);
  const hashes = kept.map((i) => pool.hashes[i] as string);
  return {
    pool: { teams: kept.map((i) => pool.teams[i] as GenerationTeamPool["teams"][number]), hashes, known_synthetic: syntheticTeamHashes(hashes) },
    refused: { teams: pool.hashes.length - kept.length, entities: [...counts].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([entity, teams]) => ({ entity, teams })) },
  };
}
