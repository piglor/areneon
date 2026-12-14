// The ledger in force after run-time revocations, as a delta from the run's root ledger (ADR-031 section 4, N7 S8). The event log holds
// only the hash of each revised ledger (`ledger` events), and the revised ledger is what the shadow's tally made of the root, so a
// resumed run must be handed it. The delta is small (the corpora a run added, the entity rows that changed, the revoked list and the
// pairs that fell out of admission); `applyLedgerDelta` rebuilds the ledger and the caller checks its hash against the log.
import { type BackendAdmission, jcs, readBackendAdmission } from "@areneon/differential";

type Json = Parameters<typeof jcs>[0];
export interface LedgerDelta {
  corpora: BackendAdmission["corpora"];
  entities: BackendAdmission["entities"];
  revoked: BackendAdmission["revoked"];
  /** The root's pairs that are no longer admitted, as `[a, b]`. */
  pairs_removed: [string, string][];
}

const same = (a: unknown, b: unknown): boolean => a !== undefined && b !== undefined && jcs(a as Json) === jcs(b as Json);
const byId = <T extends { id: string }>(a: T, b: T): number => (a.id < b.id ? -1 : 1);

/** What `current` changed in `root`, or null when nothing. */
export function ledgerDelta(root: BackendAdmission, current: BackendAdmission): LedgerDelta | null {
  if (root === current) return null;
  const rootCorpora = new Set(root.corpora.map((c) => c.id));
  const rootEntities = new Map(root.entities.map((e) => [e.id, e]));
  // A tally that revoked nothing leaves the pairs as they were, in the same order: no key to build for each.
  const unchanged = root.pairs.length === current.pairs.length && root.pairs.every((p, i) => p.a === current.pairs[i]?.a && p.b === current.pairs[i]?.b);
  const kept = unchanged ? new Set<string>() : new Set(current.pairs.map((p) => `${p.a}\0${p.b}`));
  const delta: LedgerDelta = {
    corpora: current.corpora.filter((c) => !rootCorpora.has(c.id)),
    entities: current.entities.filter((e) => !same(e, rootEntities.get(e.id))),
    revoked: current.revoked,
    pairs_removed: unchanged ? [] : root.pairs.filter((p) => !kept.has(`${p.a}\0${p.b}`)).map((p) => [p.a, p.b]),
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
