/* eslint-disable @typescript-eslint/no-explicit-any */
// The DatasetRebind's share of the sample corpus (ADR-008 section 2, #1636): a fixed record (not the committed one, so
// the samples never move with it) and schema-invalid mutations of it. The record is read by the dataset reader
// (`readDataset` in team-dataset); its own structural refusals are held there, so there are no reader-invalid samples.

type Cases = Record<string, unknown>;

const hexOf = (c: string): string => c.repeat(64);

const manifest = (commit: string) => ({
  format_id: "gen9championsvgc2026regmc",
  format_rules_hash: hexOf("a"),
  regulation: "M-C",
  ruleset_hash: hexOf("b"),
  showdown_commit: commit.repeat(40),
});

const split = (name: string, teams: number, differing = 0) => ({
  split: name,
  teams,
  round_trip: teams,
  valid: teams,
  team_hash: teams,
  canonical_team_hash: teams,
  labels: teams,
  record_set: teams,
  differing,
});

function record(): any {
  return {
    schema_version: 1,
    format_id: "gen9championsvgc2026regmc",
    dataset_id: "sample-v1",
    dataset_hash: hexOf("c"),
    old_version_manifest: manifest("1"),
    new_version_manifest: manifest("2"),
    vocabulary: {
      old_hash: hexOf("e"),
      new_hash: hexOf("f"),
      old_engine_data_hash: hexOf("1"),
      new_engine_data_hash: hexOf("2"),
      differing_fields: ["engine_data_hash", "showdown_commit"],
      unchanged_hash: hexOf("3"),
    },
    verification: {
      splits: [split("dev", 100), split("validation", 100), split("training", 1000)],
      differences: [],
      negative_control: { tampered: 2, tampered_caught: 2, illegal: 2, illegal_caught: 2 },
      digest: hexOf("d"),
    },
  };
}

function mutated(change: (copy: any) => void): Record<string, unknown> {
  const copy = record();
  change(copy);
  return copy;
}

export function datasetRebindSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  return {
    valid: {
      "dataset-rebind/v1": record(),
      "dataset-rebind/approved": mutated((c) => (c.approval = { journal: 1, record_sha256: hexOf("0") })),
      "dataset-rebind/declared-difference": mutated((c) => {
        c.verification.splits[0] = split("dev", 100, 1);
        c.verification.differences = [{ split: "dev", index: 7, fields: ["valid"] }];
      }),
    },
    invalid: {
      "dataset-rebind/extra-field": mutated((c) => (c.note = "x")),
      "dataset-rebind/fractional-approval": mutated((c) => (c.approval = { journal: 1.5, record_sha256: hexOf("0") })),
      "dataset-rebind/zero-approval": mutated((c) => (c.approval = { journal: 0, record_sha256: hexOf("0") })),
      "dataset-rebind/approval-without-hash": mutated((c) => (c.approval = { journal: 1 })),
      "dataset-rebind/short-commit": mutated((c) => (c.old_version_manifest.showdown_commit = "7244fe8e")),
      "dataset-rebind/manifest-extra-field": mutated((c) => (c.new_version_manifest.note = "x")),
      "dataset-rebind/bad-dataset-hash": mutated((c) => (c.dataset_hash = "abc")),
      "dataset-rebind/unknown-split": mutated((c) => (c.verification.splits[0].split = "test")),
      "dataset-rebind/fractional-count": mutated((c) => (c.verification.splits[0].teams = 1.5)),
      "dataset-rebind/no-vocabulary": mutated((c) => delete c.vocabulary),
      "dataset-rebind/vocabulary-extra-field": mutated((c) => (c.vocabulary.note = "x")),
      "dataset-rebind/vocabulary-no-differing-field": mutated((c) => (c.vocabulary.differing_fields = [])),
      "dataset-rebind/vocabulary-roster-field": mutated((c) => (c.vocabulary.differing_fields = ["roster"])),
      "dataset-rebind/vocabulary-bad-hash": mutated((c) => (c.vocabulary.old_hash = "abc")),
      "dataset-rebind/negative-count": mutated((c) => (c.verification.splits[0].differing = -1)),
      "dataset-rebind/no-splits": mutated((c) => (c.verification.splits = [])),
      "dataset-rebind/no-negative-control": mutated((c) => (c.verification.negative_control.tampered = 0)),
      "dataset-rebind/empty-difference-fields": mutated((c) => (c.verification.differences = [{ split: "dev", index: 0, fields: [] }])),
      "dataset-rebind/missing-verification": mutated((c) => delete c.verification),
      "dataset-rebind/missing-digest": mutated((c) => delete c.verification.digest),
      "dataset-rebind/next-version": mutated((c) => (c.schema_version = 2)),
    },
    readerInvalid: {},
  };
}
