// The ShareOrder's share of the sample corpus (ADR-008 section 2).
// Placeholders that pin a shape: hashes and commits are single repeated digits.

type Cases = Record<string, unknown>;

/* eslint-disable @typescript-eslint/no-explicit-any */
type Rec = Record<string, any>;

export function shareOrderSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  const full: Rec = {
    schema_version: 1,
    data_class: "synthetic",
    run_key: "tiny-run",
    run_config_hash: "a".repeat(64),
    generation: 1,
    attempt: 1,
    pair: { of_generation: 0, battle: "b".repeat(64), preview: "c".repeat(64) },
    plan_hash: "d".repeat(64),
    games: 40,
    shares: 4,
    code_commit: "1".repeat(40),
    play: { kind: "native", backend_commit: "2".repeat(40), admission_hash: "e".repeat(64), audit: { kind: "full" }, shadow_games: [0, 5, 13, 39] },
  };
  const change = (edit: (copy: Rec) => void): Rec => {
    const copy = structuredClone(full);
    edit(copy);
    return copy;
  };
  const shadow = (games: number[]): Rec => change((copy) => (copy.play.shadow_games = games));
  const valid: Cases = {
    "share-order/native-full-audit": full,
    "share-order/native-sampled-audit": change((copy) => {
      copy.generation = 7;
      copy.attempt = 2;
      copy.pair.of_generation = 6;
      copy.play.audit = { kind: "sampled", stride: 13 };
      copy.claim = 3;
    }),
    "share-order/showdown": change((copy) => (copy.play = { kind: "showdown" })),
  };
  const invalid: Cases = {
    "share-order/extra-field": change((copy) => (copy.machine = "x")),
    "share-order/next-version": change((copy) => (copy.schema_version = 2)),
    "share-order/not-synthetic": change((copy) => (copy.data_class = "public")),
    "share-order/unlabelled": change((copy) => delete copy.data_class),
    "share-order/generation-zero": change((copy) => (copy.generation = 0)),
    "share-order/attempt-zero": change((copy) => (copy.attempt = 0)),
    "share-order/no-shares": change((copy) => (copy.shares = 0)),
    "share-order/fractional-shares": change((copy) => (copy.shares = 1.5)),
    "share-order/one-checkpoint": change((copy) => delete copy.pair.preview),
    "share-order/short-plan-hash": change((copy) => (copy.plan_hash = "d".repeat(63))),
    "share-order/audit-off": change((copy) => (copy.play.audit = { kind: "off" })),
    "share-order/sampled-without-a-stride": change((copy) => (copy.play.audit = { kind: "sampled" })),
    "share-order/full-with-a-stride": change((copy) => (copy.play.audit.stride = 13)),
    "share-order/native-without-a-ledger": change((copy) => delete copy.play.admission_hash),
    "share-order/native-without-a-shadow-sample": change((copy) => delete copy.play.shadow_games),
    "share-order/showdown-with-a-shadow-sample": change((copy) => (copy.play = { kind: "showdown", shadow_games: [] })),
    "share-order/claim-zero": change((copy) => (copy.claim = 0)),
  };
  const readerInvalid: Cases = {
    "share-order/more-shares-than-games": change((copy) => (copy.shares = 41)),
    "share-order/pair-of-the-same-generation": change((copy) => (copy.pair.of_generation = 1)),
    "share-order/shadow-games-unsorted": shadow([5, 0]),
    "share-order/shadow-game-twice": shadow([5, 5]),
    "share-order/shadow-game-outside-the-plan": shadow([0, 40]),
  };
  return { valid, invalid, readerInvalid };
}
