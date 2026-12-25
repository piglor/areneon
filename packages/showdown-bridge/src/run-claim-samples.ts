// The RunClaim's share of the sample corpus (ADR-008 section 2): made-up numbers and hashes of a repeated digit.

type Cases = Record<string, unknown>;

export function runClaimSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  const first = { schema_version: 1, data_class: "synthetic", run_key: "tiny-run", run_config_hash: "a".repeat(64), claim: 1, holder: "0".repeat(32) };
  const later = { ...first, claim: 3, holder: "1".repeat(32), from_generation: 41 };
  const { holder: _, ...unheld } = later;
  return {
    valid: { "run-claim/first": first, "run-claim/later": later },
    invalid: {
      "run-claim/extra-field": { ...later, host: "a-name" },
      "run-claim/from-null": { ...later, from_generation: null },
      "run-claim/next-version": { ...later, schema_version: 2 },
      "run-claim/no-holder": unheld,
      "run-claim/not-synthetic": { ...later, data_class: "public" },
      "run-claim/number-zero": { ...later, claim: 0 },
      "run-claim/short-holder": { ...later, holder: "1".repeat(31) },
    },
    readerInvalid: {},
  };
}
