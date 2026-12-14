// The ledger in force after run-time revocations, as a delta from the run's root ledger (ADR-031 section 4, N7 S8). The event log holds
// only the hash of each revised ledger (`ledger` events), and the revised ledger is what the shadow's tally made of the root, so a
// resumed run must be handed it. The delta is small (the corpora a run added, the entity rows that changed, the revoked list and the
// pairs that fell out of admission); `applyLedgerDelta` rebuilds the ledger and the caller checks its hash against the log.
import { type BackendAdmission, readBackendAdmission } from "@areneon/differential";

export interface LedgerDelta {
  corpora: BackendAdmission["corpora"];
  entities: BackendAdmission["entities"];
  revoked: BackendAdmission["revoked"];
  /** The root's pairs that are no longer admitted, as `[a, b]`. */
  pairs_removed: [string, string][];
}

/**
 * Whether two ledger entities hold the same JSON, whatever the order of their keys (what comparing their canonical forms says, without
 * printing both: an entity of the ledger is plain, finite JSON). The tally leaves almost all of them alone, so most calls end at the first leaf.
 */
function sameJson(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) return a.length === (b as unknown[]).length && a.every((item, i) => sameJson(item, (b as unknown[])[i]));
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length && keys.every((key) => Object.hasOwn(right, key) && sameJson(left[key], right[key]));
}
const same = (a: unknown, b: unknown): boolean => a !== undefined && b !== undefined && sameJson(a, b);
const byId = <T extends { id: string }>(a: T, b: T): number => (a.id < b.id ? -1 : 1);

/** What `current` changed in `root`, or null when nothing. */
export function ledgerDelta(root: BackendAdmission, current: BackendAdmission): LedgerDelta | null {
  if (root === current) return null;
  const rootCorpora = new Set(root.corpora.map((c) => c.id));
  const rootEntities = new Map(root.entities.map((e) => [e.id, e]));
  const kept = new Set(current.pairs.map((p) => `${p.a}\0${p.b}`));
  const delta: LedgerDelta = {
    corpora: current.corpora.filter((c) => !rootCorpora.has(c.id)),
    entities: current.entities.filter((e) => !same(e, rootEntities.get(e.id))),
    revoked: current.revoked,
    pairs_removed: root.pairs.filter((p) => !kept.has(`${p.a}\0${p.b}`)).map((p) => [p.a, p.b]),
  };
  const empty = delta.corpora.length === 0 && delta.entities.length === 0 && delta.revoked.length === root.revoked.length && delta.pairs_removed.length === 0;
  return empty ? null : delta;
}

/** The ledger a delta makes of its root, read as a ledger (a delta that is not this root's fails the reader). */
export function applyLedgerDelta(root: BackendAdmission, delta: LedgerDelta): BackendAdmission {
  const changed = new Map(delta.entities.map((e) => [e.id, e]));
  const entities = [...root.entities.map((e) => changed.get(e.id) ?? e), ...delta.entities.filter((e) => !root.entities.some((r) => r.id === e.id))].sort(byId);
  const removed = new Set(delta.pairs_removed.map(([a, b]) => `${a}\0${b}`));
  const next: BackendAdmission = {
    ...root,
    corpora: [...root.corpora, ...delta.corpora].sort(byId),
    entities,
    pairs: root.pairs.filter((p) => !removed.has(`${p.a}\0${p.b}`)),
    revoked: [...delta.revoked].sort(byId),
  };
  return readBackendAdmission(structuredClone(next), { showdown_commit: root.showdown_commit });
}
