// The legality outcome and its service (ADR-033 section 5, option 2(a), step A4).
//
// An outcome is what `buildAssumedSet` asks the pinned engine about one pre-validation `PokemonSet`: `validateSet`,
// `exportPaste` and the `importPaste` round trip. It is a pure function of (format, pin, set), so the native
// `LegalityCache` (crates/areneon-observe `legality.rs`) keys it by the SHA-256 of the JCS of `{format_id, showdown_commit,
// set}` and asks this service only for what it has not seen. Nothing here is a game rule: the verdict is the pinned
// `TeamValidator`'s and the paste the pinned `Teams.export`'s. The service is a long-lived process
// (`scripts/legality-service.ts`): one JSON line in, one JSON line out, in order.
import { createHash } from "node:crypto";
import { canonicalJson, jcs, type Json } from "./canonical-json.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import { exportPaste, importPaste } from "./teams.ts";

/** The value of a cache entry: the validator's words are kept for the refusal count. */
export interface LegalityOutcome {
  verdict: "legal" | "refused";
  problems: string[];
  /** The engine's canonical paste of the set; null when the validator refused it. */
  paste: string | null;
  /** The paste imports back to one Pokemon that exports to the same paste. False when refused. */
  round_trip_ok: boolean;
}

/** The cache key (ADR-033 section 5): SHA-256 of the pinned JCS form of `{format_id, showdown_commit, set}`, lower-case hex. */
export function legalityKey(format_id: string, showdown_commit: string, set: PokemonSet): string {
  return createHash("sha256").update(jcs({ format_id, showdown_commit, set } as unknown as Json)).digest("hex");
}

/**
 * The outcome of one set. A refused set has no paste. A legal set whose canonical paste does not import back unchanged
 * (or does not import at all) has `round_trip_ok: false`: `buildAssumedSet` refuses it, the cache stores the fact.
 */
export function legalityOutcome(engine: Engine, format_id: string, set: PokemonSet): LegalityOutcome {
  const problems = engine.sim.TeamValidator.get(format_id).validateSet(structuredClone(set), {}) ?? [];
  if (problems.length > 0) return { verdict: "refused", problems: [...problems], paste: null, round_trip_ok: false };
  const paste = exportPaste(engine, [set]);
  let ok: boolean;
  try {
    const back = importPaste(engine, paste);
    ok = back.length === 1 && exportPaste(engine, back) === paste;
  } catch {
    ok = false;
  }
  return { verdict: "legal", problems: [], paste, round_trip_ok: ok };
}

/** A fixed refusal word of the service; no engine text or input value is repeated. */
export class LegalityServiceError extends Error {
  override name = "LegalityServiceError";
}

const isRecord = (v: unknown): v is { [key: string]: unknown } => typeof v === "object" && v !== null && !Array.isArray(v);

/** The fields and types of a `PokemonSet` as the engine's own sets have them; anything else is refused, never guessed. */
function readSet(value: unknown): PokemonSet {
  if (!isRecord(value)) throw new LegalityServiceError("a set is an object");
  const keys = Object.keys(value).sort().join(",");
  if (keys !== "ability,evs,gender,item,ivs,level,moves,name,nature,species") throw new LegalityServiceError("a set holds exactly the ten PokemonSet fields");
  const str = ["ability", "gender", "item", "name", "nature", "species"] as const;
  for (const k of str) if (typeof value[k] !== "string") throw new LegalityServiceError("a set text field is not a string");
  if (!Number.isSafeInteger(value.level)) throw new LegalityServiceError("a set level is not an integer");
  if (!Array.isArray(value.moves) || !value.moves.every((m) => typeof m === "string")) throw new LegalityServiceError("a set's moves are not a list of strings");
  for (const k of ["evs", "ivs"] as const) {
    const table = value[k];
    if (!isRecord(table) || Object.keys(table).sort().join(",") !== "atk,def,hp,spa,spd,spe" || !Object.values(table).every((n) => Number.isSafeInteger(n))) throw new LegalityServiceError("a set's stat table is not the six integer stats");
  }
  return value as unknown as PokemonSet;
}

/**
 * Answer one request line: `{"format_id": "...", "showdown_commit": "...", "sets": [set, ...]}` gives
 * `{"outcomes": [outcome, ...]}` in order, or `{"error": "<fixed words>"}`. The format and pin must be the engine's own: an
 * outcome of another pin must never reach a cache keyed by this one.
 */
export function serveLegality(engine: Engine, formatId: string, line: string): string {
  try {
    let request: unknown;
    try {
      request = JSON.parse(line);
    } catch {
      throw new LegalityServiceError("the request is not JSON");
    }
    if (!isRecord(request) || Object.keys(request).sort().join(",") !== "format_id,sets,showdown_commit") throw new LegalityServiceError("a request holds exactly format_id, showdown_commit and sets");
    if (request.format_id !== formatId) throw new LegalityServiceError("the format is not the service's format");
    if (request.showdown_commit !== engine.commit) throw new LegalityServiceError("the pin is not the service's pin");
    if (!Array.isArray(request.sets)) throw new LegalityServiceError("sets is not a list");
    const outcomes = request.sets.map((set) => legalityOutcome(engine, formatId, readSet(set)));
    return canonicalJson({ outcomes } as unknown as Json);
  } catch (error) {
    // The engine's own words and any input are never echoed; a defect in the engine is a refusal of the batch, not an outcome.
    const words = error instanceof LegalityServiceError ? error.message : "the engine refused the batch";
    return canonicalJson({ error: words });
  }
}

/** Read request lines from `input` until it ends and write one response line each, in order. */
export async function runLegalityService(engine: Engine, formatId: string, input: AsyncIterable<string>, write: (line: string) => void): Promise<void> {
  for await (const line of input) {
    if (line === "") continue;
    write(`${serveLegality(engine, formatId, line)}\n`);
  }
}
