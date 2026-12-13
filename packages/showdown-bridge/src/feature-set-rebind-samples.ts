/* eslint-disable @typescript-eslint/no-explicit-any */
// The FeatureSetRebind's share of the sample corpus (ADR-008 section 2, #1636): a fixed record (not the committed one, so the
// samples never move with it) and schema-invalid mutations of it. The record is read by the run's feature-set gate
// (`featureSetup`); its structural refusals are held in its own test, so there are no reader-invalid samples.

type Cases = Record<string, unknown>;

const hexOf = (c: string): string => c.repeat(64);

const side = (commit: string, n: string) => ({ showdown_commit: commit.repeat(40), engine_data_hash: hexOf(n), feature_set_hash: hexOf(n === "1" ? "a" : "b") });

function record(): any {
  return {
    schema_version: 1,
    format_id: "gen9championsvgc2026regmc",
    feature_set: "probe-outcome/1",
    old: side("1", "1"),
    new: side("2", "2"),
    identity: { differing_fields: ["history_facts_format", "history_facts_sha256", "version_manifest.showdown_commit"], unchanged_hash: hexOf("3") },
    verification: {
      corpus: [{ id: "random", decisions: 100, differing: 0 }],
      corpus_digest: hexOf("c"),
      decisions: 100,
      differing: 0,
      differing_share_ppm: 0,
      differences: [],
      differences_digest: hexOf("d"),
      negative_control: { tampered: 2, tampered_caught: 2 },
    },
  };
}

function mutated(change: (copy: any) => void): Record<string, unknown> {
  const copy = record();
  change(copy);
  return copy;
}

export function featureSetRebindSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  return {
    valid: {
      "feature-set-rebind/v1": record(),
      "feature-set-rebind/approved": mutated((c) => (c.approval = { journal: 1, record_sha256: hexOf("0") })),
      "feature-set-rebind/declared-difference": mutated((c) => {
        c.verification.corpus[0].differing = 1;
        c.verification.differing = 1;
        c.verification.differing_share_ppm = 10000;
        c.verification.differences = [{ decision: "random|battle-1|p1|7", old_digest: hexOf("4"), new_digest: hexOf("5") }];
      }),
    },
    invalid: {
      "feature-set-rebind/extra-field": mutated((c) => (c.note = "x")),
      "feature-set-rebind/fractional-approval": mutated((c) => (c.approval = { journal: 1.5, record_sha256: hexOf("0") })),
      "feature-set-rebind/zero-approval": mutated((c) => (c.approval = { journal: 0, record_sha256: hexOf("0") })),
      "feature-set-rebind/approval-without-hash": mutated((c) => (c.approval = { journal: 1 })),
      "feature-set-rebind/short-commit": mutated((c) => (c.old.showdown_commit = "7244fe8e")),
      "feature-set-rebind/bad-feature-set-hash": mutated((c) => (c.new.feature_set_hash = "abc")),
      "feature-set-rebind/side-extra-field": mutated((c) => (c.old.note = "x")),
      "feature-set-rebind/no-differing-field": mutated((c) => (c.identity.differing_fields = [])),
      "feature-set-rebind/other-differing-field": mutated((c) => (c.identity.differing_fields = ["mechanics_config_hash"])),
      "feature-set-rebind/bad-unchanged-hash": mutated((c) => (c.identity.unchanged_hash = "abc")),
      "feature-set-rebind/fractional-count": mutated((c) => (c.verification.decisions = 1.5)),
      "feature-set-rebind/negative-count": mutated((c) => (c.verification.differing = -1)),
      "feature-set-rebind/no-corpus": mutated((c) => (c.verification.corpus = [])),
      "feature-set-rebind/no-negative-control": mutated((c) => (c.verification.negative_control.tampered = 0)),
      "feature-set-rebind/missing-verification": mutated((c) => delete c.verification),
      "feature-set-rebind/missing-digest": mutated((c) => delete c.verification.differences_digest),
      "feature-set-rebind/next-version": mutated((c) => (c.schema_version = 2)),
    },
    readerInvalid: {},
  };
}
