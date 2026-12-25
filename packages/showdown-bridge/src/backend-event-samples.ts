// The BackendEvent share of the sample corpus (ADR-008 section 2, ADR-031 section 4). Each sample is one event: a one-line log
// (seq 0, the genesis prev). Reader-invalid ones pass the schema and break one rule a one-line log can show; the chain rules
// need several lines and are tested on logs in both readers (packages/differential/test/backend-event.test.ts,
// tests/contracts/test_backend_event.py).
type Cases = Record<string, unknown>;

const GENESIS = "0".repeat(64);
const base = { schema_version: 1, seq: 0, prev: GENESIS, at: 1_800_000_000, generation: 4, attempt: 2 };

const ledger = (): Record<string, unknown> => ({ ...base, kind: "ledger", cause: "shadow_difference", admission_hash: "a".repeat(64) });
const taint = (): Record<string, unknown> => ({ ...base, kind: "taint", cause: "shadow_difference", generations: [1, 2, 3] });
const clear = (): Record<string, unknown> => ({ ...base, kind: "clear", cause: "owner_decision", generations: [1] });
const mode = (): Record<string, unknown> => ({ ...base, kind: "mode", cause: "consecutive_differences", backend_mode: "showdown" });

const check = (): Record<string, unknown> => ({ ...base, kind: "check", cause: "declared", state_hash: "b".repeat(64) });

const change = (make: () => Record<string, unknown>, fn: (copy: Record<string, unknown>) => void): Record<string, unknown> => {
  const copy = make();
  fn(copy);
  return copy;
};

export function backendEventSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  return {
    valid: {
      "backend-event/ledger": ledger(),
      "backend-event/taint": taint(),
      "backend-event/mode-showdown": mode(),
      "backend-event/mode-arm-single-difference": change(mode, (e) => (e.cause = "arm_single_difference")),
      "backend-event/mode-canary-failure": change(mode, (e) => (e.cause = "canary_failure")),
      "backend-event/mode-host-failure": change(mode, (e) => (e.cause = "host_failure")),
      "backend-event/check-declared": check(),
      "backend-event/check-dropped": change(check, (e) => (e.cause = "dropped")),
      "backend-event/check-recorded": change(check, (e) => (e.cause = "recorded")),
      "backend-event/mode-check-overdue": change(mode, (e) => (e.cause = "check_overdue")),
      "backend-event/mode-check-difference": change(mode, (e) => (e.cause = "check_difference")),
      "backend-event/ledger-check-difference": change(ledger, (e) => (e.cause = "check_difference")),
      "backend-event/taint-check-difference": change(taint, (e) => (e.cause = "check_difference")),
      "backend-event/mode-owner-native-journal": change(mode, (e) => {
        e.cause = "owner_decision";
        e.backend_mode = "native";
        e.journal = 25152;
      }),
      "backend-event/mode-owner-native": change(mode, (e) => {
        e.cause = "owner_decision";
        e.backend_mode = "native";
      }),
    },
    invalid: {
      "backend-event/extra-field": change(ledger, (e) => (e.note = "x")),
      "backend-event/attempt-zero": change(ledger, (e) => (e.attempt = 0)),
      "backend-event/unknown-kind": change(ledger, (e) => (e.kind = "revoke")),
      "backend-event/unknown-cause": change(ledger, (e) => (e.cause = "because")),
      "backend-event/fractional-seq": change(ledger, (e) => (e.seq = 0.5)),
      "backend-event/short-prev": change(ledger, (e) => (e.prev = "0".repeat(63))),
      "backend-event/empty-generations": change(taint, (e) => (e.generations = [])),
      "backend-event/short-state-hash": change(check, (e) => (e.state_hash = "b".repeat(63))),
      "backend-event/journal-zero": change(clear, (e) => (e.journal = 0)),
      "backend-event/unknown-mode": change(mode, (e) => (e.backend_mode = "gpu")),
    },
    readerInvalid: {
      "backend-event/cause-for-another-kind": change(ledger, (e) => (e.cause = "owner_decision")),
      "backend-event/ledger-without-hash": change(ledger, (e) => delete e.admission_hash),
      "backend-event/taint-of-later-generation": change(taint, (e) => (e.generations = [1, 4])),
      "backend-event/taint-unsorted": change(taint, (e) => (e.generations = [3, 1])),
      "backend-event/clear-of-untainted": clear(),
      "backend-event/arm-single-difference-native": change(mode, (e) => {
        e.cause = "arm_single_difference";
        e.backend_mode = "native";
      }),
      "backend-event/canary-failure-native": change(mode, (e) => {
        e.cause = "canary_failure";
        e.backend_mode = "native";
      }),
      "backend-event/check-without-its-state": change(check, (e) => delete e.state_hash),
      "backend-event/check-of-a-mode-cause": change(check, (e) => (e.cause = "check_difference")),
      "backend-event/mode-with-a-state": change(mode, (e) => (e.state_hash = "b".repeat(64))),
      "backend-event/recorded-on-mode": change(mode, (e) => (e.cause = "recorded")),
      "backend-event/check-overdue-native": change(mode, (e) => {
        e.cause = "check_overdue";
        e.backend_mode = "native";
      }),
      "backend-event/check-overdue-on-ledger": change(ledger, (e) => (e.cause = "check_overdue")),
      "backend-event/journal-without-owner-decision": change(mode, (e) => (e.journal = 25152)),
      "backend-event/canary-failure-on-ledger": change(ledger, (e) => (e.cause = "canary_failure")),
      "backend-event/arm-single-difference-on-ledger": change(ledger, (e) => (e.cause = "arm_single_difference")),
      "backend-event/mode-native-on-showdown-cause": change(mode, (e) => (e.backend_mode = "native")),
    },
  };
}
