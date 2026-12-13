// The comparison step of the feature-set rebind (Redmine #1636): two pins' facts (`feature-set-rebind-facts.ts`) become the record
// `config/identity/feature-set-rebind-*.json` or are refused. The record states what the two pins share and what they do not, and
// is never an identity: every decision whose rows differ is declared.
import { createHash } from "node:crypto";
import { ALLOWED_DIFFERING_FIELDS, type FeatureSetRebind, featureSetHash, featureSetRebindSha256, jcs, unchangedHash } from "@areneon/showdown-bridge";
import type { PinFacts } from "./feature-set-rebind-facts.ts";

export class FeatureSetRebindVerifyError extends Error {
  override name = "FeatureSetRebindVerifyError";
}
const bad = (message: string): never => {
  throw new FeatureSetRebindVerifyError(message);
};

const FORMAT = "gen9championsvgc2026regmc";
const sha256 = (text: string): string => createHash("sha256").update(text).digest("hex");

/** The leaf paths of an identity (dotted through objects) with their JCS bytes. */
function leaves(value: unknown, prefix = ""): Map<string, string> {
  const out = new Map<string, string>();
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    for (const [key, child] of Object.entries(value)) for (const [path, text] of leaves(child, prefix === "" ? key : `${prefix}.${key}`)) out.set(path, text);
  } else out.set(prefix, jcs(value as never));
  return out;
}

/** The sorted leaf paths whose values differ (or exist in one identity only). */
export function differingFields(old: object, now: object): string[] {
  const a = leaves(old);
  const b = leaves(now);
  return [...new Set([...a.keys(), ...b.keys()])].filter((path) => a.get(path) !== b.get(path)).sort();
}

interface Measured {
  differences: { decision: string; old_digest: string; new_digest: string }[];
  corpus: { id: string; decisions: number; differing: number }[];
}

function measure(old: PinFacts, now: PinFacts): Measured {
  const differences: Measured["differences"] = [];
  const counts = new Map<string, { decisions: number; differing: number }>(old.corpus.map((c) => [c.id, { decisions: 0, differing: 0 }]));
  old.decisions.forEach((d, i) => {
    const other = now.decisions[i];
    if (other === undefined || other.id !== d.id || other.revive !== d.revive) bad("the two pins read different decisions");
    const entry = counts.get(d.id.split("|")[0] as string) as { decisions: number; differing: number };
    entry.decisions += 1;
    if (d.digest !== (other as { digest: string }).digest) {
      // A pin moves a feature row only where history-facts/3 does: a Pokemon revived by Revival Blessing (#1637). Anything else is not this cut.
      if (!d.revive) bad(`a decision without a revive in its channel differs between the pins: ${d.id}`);
      entry.differing += 1;
      differences.push({ decision: d.id, old_digest: d.digest, new_digest: (other as { digest: string }).digest });
    }
  });
  return { differences, corpus: old.corpus.map((c) => ({ id: c.id, ...(counts.get(c.id) as { decisions: number; differing: number }) })) };
}

/** How many tampered decisions the comparison declares: each must be found as a new difference (it cannot hide one). */
const TAMPERED = 3;

/** The record body (no approval) two pins' facts prove, or a refusal that names the rule that failed. */
export function compareFacts(old: PinFacts, now: PinFacts): FeatureSetRebind {
  if (old.schema_version !== 1 || now.schema_version !== 1) bad("the facts are not schema version 1");
  if (old.feature_set !== now.feature_set) bad("the two pins' facts are of different feature sets");
  if (old.showdown_commit === now.showdown_commit) bad("the two pins' facts are of the same Showdown commit");
  if (old.named_hash !== now.named_hash) bad("the two pins' facts were read for different run configs");
  // Each side's hash is the hash of the identity it states: the identity the comparison holds is the one the hash names.
  if (featureSetHash(old.identity as never) !== old.computed_hash || featureSetHash(now.identity as never) !== now.computed_hash) bad("a side's identity does not hash to the hash its facts state");
  if (old.computed_hash !== old.named_hash) bad("the old pin does not compute the hash the run config names");
  if (now.computed_hash === now.named_hash) bad("the new pin computes the hash the run config names: no rebind is needed");
  if (old.corpus_digest !== now.corpus_digest) bad("the two pins read different corpora");
  if (old.decisions.length !== now.decisions.length || old.decisions.length < 1) bad("the two pins read different numbers of decisions");
  if (jcs(old.corpus as never) !== jcs(now.corpus as never)) bad("the two pins read different corpora");
  const fields = differingFields(old.identity, now.identity);
  const outside = fields.filter((f) => !(ALLOWED_DIFFERING_FIELDS as readonly string[]).includes(f));
  if (outside.length > 0) bad(`the two identities differ in a field a pin may not change: ${outside.join(", ")}`);
  const unchanged = unchangedHash(now.identity, fields);
  if (unchanged !== unchangedHash(old.identity, fields)) bad("the unchanged parts of the two identities differ");
  const found = measure(old, now);
  // Negative control: decisions of the new pin whose rows are tampered with must all be declared.
  const equal = old.decisions.map((d, i) => i).filter((i) => (old.decisions[i] as { digest: string }).digest === (now.decisions[i] as { digest: string }).digest);
  if (equal.length < TAMPERED) bad("too few equal decisions to run the negative control");
  const picked = new Set(Array.from({ length: TAMPERED }, (_, k) => equal[Math.floor(((k + 1) * equal.length) / (TAMPERED + 1))]));
  const tampered = { ...now, decisions: now.decisions.map((d, i) => (picked.has(i) ? { ...d, digest: sha256(`tampered:${d.digest}`), revive: true } : d)) };
  const control = { ...old, decisions: old.decisions.map((d, i) => (picked.has(i) ? { ...d, revive: true } : d)) };
  const caught = measure(control, tampered).differences.length - found.differences.length;
  if (caught !== TAMPERED) bad(`the negative control failed: ${caught} of ${TAMPERED} tampered decisions were declared`);
  const differing = found.differences.length;
  const decisions = old.decisions.length;
  return {
    schema_version: 1,
    format_id: FORMAT,
    feature_set: old.feature_set,
    old: { showdown_commit: old.showdown_commit, engine_data_hash: old.engine_data_hash, feature_set_hash: old.computed_hash },
    new: { showdown_commit: now.showdown_commit, engine_data_hash: now.engine_data_hash, feature_set_hash: now.computed_hash },
    identity: { differing_fields: fields as FeatureSetRebind["identity"]["differing_fields"], unchanged_hash: unchanged },
    verification: {
      corpus: found.corpus as FeatureSetRebind["verification"]["corpus"],
      corpus_digest: old.corpus_digest,
      decisions,
      differing,
      differing_share_ppm: Math.floor((differing * 1_000_000) / decisions),
      differences: found.differences,
      differences_digest: sha256(jcs(found.differences as never)),
      negative_control: { tampered: TAMPERED, tampered_caught: caught },
    },
  };
}

/** The file name a record is committed under. */
export const recordFileName = (record: FeatureSetRebind): string => `feature-set-rebind-${record.old.feature_set_hash.slice(0, 12)}-${record.new.feature_set_hash.slice(0, 12)}.json`;

/** The committed record is the verified one in everything but its approval. */
export function checkCommitted(verified: unknown, committed: unknown): void {
  const strip = (r: unknown): string => {
    const { approval: _approval, ...rest } = r as Record<string, unknown>;
    return jcs(rest as never);
  };
  if (strip(verified) !== strip(committed)) bad("the committed record differs from the verified one in more than its approval");
}

/** The record with a placeholder approval, for an end-to-end read in a temporary directory. Never the owner's approval. */
export function approveForTest(record: unknown): FeatureSetRebind {
  return { ...(record as FeatureSetRebind), approval: { journal: 1, record_sha256: featureSetRebindSha256(record as object) } };
}
