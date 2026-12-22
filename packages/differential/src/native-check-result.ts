// The result of the check of a run's native engine with the run's own model (ADR-031's second erratum, Check 2; `NativeCheckResult`): the
// campaign writes it, the training loop reads it. This module holds the shape and the rules a schema cannot say; whether a result is a
// pass is the reader's question of the reviewed rule record. The Python reader (`areneon_contracts.native_check_result`) refuses the same.
import { ajvFor } from "@areneon/schema/ajv";
import schema from "@areneon/schema/contracts/v1/native-check-result.schema.json" with { type: "json" };
import type { NativeCheckResult } from "@areneon/schema/types/v1/native-check-result.ts";
import { type Json, jcs } from "./canonical.ts";

export type { NativeCheckResult };

/** The most differences a result lists; `differing_battles` counts them all. */
export const MAX_LISTED_DIFFERENCES = 1_000;

export class NativeCheckResultError extends Error {
  override name = "NativeCheckResultError";
}

const validate = ajvFor("contract").compile(schema);

const ascending = <T>(values: readonly T[]): boolean => values.every((value, i) => i === 0 || (values[i - 1] as T) < value);

export function readNativeCheckResult(value: unknown): NativeCheckResult {
  if (!validate(value)) throw new NativeCheckResultError(`invalid NativeCheckResult: ${JSON.stringify(validate.errors)}`);
  const result = value as unknown as NativeCheckResult;
  const { checkpoint, corpus, closed, open, sheet_blocks: blocks, classes, unplayable, differences, differing_battles: differing, differing_entities: entities } = result;
  const rule = (holds: boolean, message: string): void => {
    if (!holds) throw new NativeCheckResultError(`native-check-result: ${message}`);
  };
  const battles = closed.battles + open.battles;
  const steps = closed.steps + open.steps;
  rule(corpus.first_index <= corpus.declared_last_index && corpus.declared_last_index <= corpus.last_index, "first_index, declared_last_index and last_index must not descend");
  rule(battles + unplayable.length === corpus.last_index - corpus.first_index + 1, "the compared and the unplayable battles must fill the index range");
  rule(corpus.extra_steps <= steps && (corpus.extra_steps === 0 || corpus.last_index > corpus.declared_last_index), "extra_steps are compared steps above declared_last_index");
  for (const { battles: played, steps: compared } of [closed, open]) rule(compared >= played, "a compared battle has at least one compared step");
  rule(open.battles === 0 ? open.steps === 0 : corpus.open_format_id !== undefined, "open battles name open_format_id, and no battle has no step");
  rule(blocks.refused <= blocks.read && (blocks.read === 0 || checkpoint.sheet_hash !== undefined), "only a model with a sheet_hash reads sheet blocks, and it refuses no more than it read");
  rule(ascending(classes.map((c) => c.id)) && classes.every((c) => c.steps <= steps), "classes must be sorted and unique, none with more steps than were compared");
  rule(ascending(unplayable.map((u) => u.index)) && ascending(differences.map((d) => d.index)), "unplayable and differences must be sorted by index, one entry each");
  const inRange = (index: number): boolean => index >= corpus.first_index && index <= corpus.last_index;
  rule([...unplayable, ...differences].every((entry) => inRange(entry.index)), "every index must be in the index range");
  const without = new Set(unplayable.map((u) => u.index));
  rule(differences.every((d) => !without.has(d.index)), "an unplayable battle has no difference");
  rule(differing <= battles && differences.length === Math.min(differing, MAX_LISTED_DIFFERENCES), "differences must list the differing battles, at most 1000 of them");
  rule(ascending(entities.map((e) => e.id)) && (entities.length === 0) === (differing === 0), "differing_entities must be sorted and unique, and empty exactly when no battle differs");
  const position = new Map(differences.map((d, at) => [d.index, at]));
  const lastListed = differences.at(-1)?.index ?? 0;
  // How many differing battles lie at or above this one; 0 when it is none itself. One above the listed ones can differ only when the list was cut.
  const differsFrom = (index: number): number => {
    const at = position.get(index);
    if (at !== undefined) return differing - at;
    return differing > differences.length && index > lastListed && inRange(index) && !without.has(index) ? differing - differences.length : 0;
  };
  rule(entities.every((e) => e.battles <= differsFrom(e.first_index)), "a differing entity names differing battles of the result, no more than there are");
  rule(entities.length === 0 || entities.some((e) => e.first_index === differences[0]?.index), "the first differing battle has a differing entity");
  return result;
}

/** Read the file's text: one canonical line with its newline. */
export function readNativeCheckResultText(text: string): NativeCheckResult {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new NativeCheckResultError("native-check-result: the file is not JSON");
  }
  const result = readNativeCheckResult(value);
  if (nativeCheckResultText(result) !== text) throw new NativeCheckResultError("native-check-result: the file is not canonical (RFC 8785, one newline)");
  return result;
}

export const nativeCheckResultText = (result: NativeCheckResult): string => `${jcs(result as unknown as Json)}\n`;
