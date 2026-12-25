// The ShareFailure's share of the sample corpus (ADR-008 section 2). Placeholders that pin a shape.

type Cases = Record<string, unknown>;

export function shareFailureSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  const full: Record<string, unknown> = { schema_version: 1, data_class: "synthetic", run_key: "tiny-run", generation: 7, attempt: 1, share: 2, order_hash: "a".repeat(64), rule: "shadow_difference" };
  const { rule: _rule, ...unruled } = full;
  const { data_class: _label, ...unlabelled } = full;
  const rule = (name: string): Record<string, unknown> => ({ ...full, rule: name });
  return {
    valid: {
      "share-failure/shadow-difference": full,
      "share-failure/tensor-difference": rule("tensor_difference"),
      "share-failure/canary-failure": rule("canary_failure"),
      "share-failure/rows-difference": rule("rows_difference"),
      "share-failure/host-failure": rule("host_failure"),
      "share-failure/other": rule("other"),
    },
    invalid: {
      "share-failure/no-rule": unruled,
      "share-failure/unknown-rule": rule("lost"),
      "share-failure/with-a-message": { ...full, message: "x" },
      "share-failure/unlabelled": unlabelled,
      "share-failure/not-synthetic": { ...full, data_class: "public" },
      "share-failure/attempt-zero": { ...full, attempt: 0 },
      "share-failure/short-order-hash": { ...full, order_hash: "a".repeat(63) },
    },
    readerInvalid: {},
  };
}
