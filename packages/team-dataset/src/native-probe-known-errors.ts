// The known errors of one version of the native probe (`config/native/probe-known-errors.v<n>.json`, reviewed). A campaign keeps the queries
// of their entities out of a ledger's evidence, so the ledger does not admit them and every reader sends them to the pinned probe. A
// difference is a known error only if it names the entity AND differs in the way the record says: anything else is a new finding.
import { mechanicsEntities, sha256Jcs } from "@areneon/differential";
import { type Engine, type ParsedMechanicsQuery, queryFacts, type Settled } from "@areneon/showdown-bridge";

export class KnownErrorsError extends Error {
  override name = "KnownErrorsError";
}

/** One known error: the entity it concerns, how both probes answer (`answerWords`), why, and the run that found it. */
export interface KnownError {
  entity: string;
  showdown: string;
  native: string;
  reason: string;
  found_in: string;
}

export interface KnownErrors {
  hash: string;
  errors: readonly KnownError[];
  /** The entities of a query that an error concerns, sorted. */
  names(query: ParsedMechanicsQuery): string[];
  /** The entity whose known error a difference is, or null for a new one. */
  explains(query: ParsedMechanicsQuery, showdown: Settled, native: Settled): string | null;
}

/** How a probe answered, in words: `computed`, `unsupported <reason>`, `refused <code>`, or the error's name. */
export function answerWords(settled: Settled): string {
  if (!settled.ok) return `error ${(settled.error as Error).name}`;
  const result = settled.result as { kind: string; reason?: string; code?: string };
  return [result.kind, result.reason ?? result.code].filter((word) => word !== undefined).join(" ");
}

const KEYS = "entity,found_in,native,reason,showdown";

/** Read the record for the probe built from `backendCommit`; null reads as no known error. */
export function readKnownErrors(engine: Engine, value: unknown, backendCommit: string): KnownErrors {
  const facts = queryFacts(engine);
  const record = (value ?? { format: "native-probe-known-errors/1", backend_commit: backendCommit, errors: [] }) as { format?: unknown; backend_commit?: unknown; errors?: unknown };
  if (record.format !== "native-probe-known-errors/1" || !Array.isArray(record.errors)) throw new KnownErrorsError("not a record of a native probe's known errors");
  if (record.backend_commit !== backendCommit) throw new KnownErrorsError("the known errors are another probe version's: a new version starts without any");
  const errors = record.errors as KnownError[];
  for (const error of errors) {
    if (Object.keys(error).sort().join() !== KEYS || Object.values(error).some((v) => typeof v !== "string" || v === "")) throw new KnownErrorsError(`a known error has exactly ${KEYS}, each a text`);
    if (!/^(ability|item|move|species|status):[a-z0-9]+$/.test(error.entity)) throw new KnownErrorsError("a known error names an ability, an item, a move, a species or a status");
  }
  const ids = errors.map((error) => error.entity);
  if (ids.some((id, i) => i > 0 && (ids[i - 1] as string) >= id)) throw new KnownErrorsError("the known errors are sorted by entity, each named once");
  const names = (query: ParsedMechanicsQuery): string[] => (ids.length === 0 ? [] : mechanicsEntities(facts.describe(query)).filter((id) => ids.includes(id)));
  return {
    hash: sha256Jcs(record as never),
    errors,
    names,
    explains(query, showdown, native) {
      const present = names(query);
      return errors.find((e) => present.includes(e.entity) && e.showdown === answerWords(showdown) && e.native === answerWords(native))?.entity ?? null;
    },
  };
}
