// The run-level native-eligible predicate of `native-wave` (ADR-032 section 7): which runs the batched loop refuses. Those consumers need TypeScript belief,
// sheet or search code that the native observation path does not port. The reasons are rule sentences, never a value of the config. The Python twin (next PR, L5a-2) is
// `areneon_ml.loop.native_eligible`; both read `fixtures/native-loop/native-eligible.json`.

/** The candidate feature sets the native path serves (ADR-033 and the probes of N3 and N4). */
export const NATIVE_FEATURE_SETS: readonly string[] = ["probe-damage/1", "probe-damage/2", "probe-outcome/1"];

export interface EligibleInput {
  /** The run config as read (`TrainingRunConfig`) or as raw JSON: only the members below are looked at. */
  config: unknown;
  /** The run plays decision-time search (a search candidate), or a Team Preview solver. Operational switches of the play script. */
  search?: boolean;
  preview_solve?: boolean;
}

const member = (value: unknown, key: string): unknown => (typeof value === "object" && value !== null ? (value as Record<string, unknown>)[key] : undefined);

/** Why a run cannot play `native-wave`, in a fixed order; an empty list means it can. */
export function nativeWaveRefusals(input: EligibleInput): string[] {
  const why: string[] = [];
  const tail = " is refused for native-wave runs (ADR-032 section 7)";
  const options = member(member(member(input.config, "model"), "encoder"), "options");
  if (member(options, "opponent_sheet") !== undefined) why.push(`the opponent_sheet encoder option${tail}`);
  const set = member(member(options, "candidate_features"), "feature_set");
  if (set !== undefined && !NATIVE_FEATURE_SETS.includes(set as string)) why.push("the candidate feature set is not served natively (ADR-032 section 7)");
  if (member(input.config, "sheet_regimes") !== undefined) why.push(`sheet_regimes${tail}`);
  if (member(member(input.config, "generation"), "search_labels") !== undefined) why.push(`generation.search_labels${tail}`);
  if (input.search === true) why.push(`a search candidate${tail}`);
  if (input.preview_solve === true) why.push(`a Team Preview solver${tail}`);
  return why;
}
