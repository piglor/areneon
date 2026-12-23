// The RunCampaignFiles' share of the sample corpus (ADR-008 section 2): made-up sizes and hashes of a repeated digit.

type Cases = Record<string, unknown>;

/* eslint-disable @typescript-eslint/no-explicit-any */
type Rec = Record<string, any>;

const file = (path: string, size: number, digit: string): Rec => ({ path, size, sha256: digit.repeat(64) });

export function runCampaignFilesSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  const base: Rec = {
    schema_version: 1,
    data_class: "synthetic",
    run_key: "tiny-run",
    run_config_hash: "a".repeat(64),
    generation: 40,
    state: "passed",
    dataset_hashes: ["b".repeat(64), "c".repeat(64)],
    files: [file("campaign.json", 512, "1"), file("pair-identity.json", 300, "2"), file("pair-tests.json", 900, "3"), file("progress/g000040/progress.json", 40_960, "4"), file("shards/shard-000.jsonl", 245_000_000, "5"), file("tests/shard-000.jsonl", 60_000_000, "6")],
  };
  const change = (edit: (copy: Rec) => void): Rec => {
    const copy = structuredClone(base);
    edit(copy);
    return copy;
  };
  const withPaths = (...paths: string[]): Rec => change((copy) => (copy.files = paths.map((path) => file(path, 1, "1"))));
  return {
    valid: {
      "run-campaign-files/finished": base,
      ...Object.fromEntries(["difference", "unplayable", "tests_failed", "rule_not_met", "hours_used", "stopped"].map((state) => [`run-campaign-files/state-${state.replaceAll("_", "-")}`, change((copy) => (copy.state = state))])),
      "run-campaign-files/one-file": change((copy) => ((copy.files = [file("campaign.json", 0, "1")]), (copy.dataset_hashes = ["b".repeat(64)]))),
    },
    invalid: {
      "run-campaign-files/extra-field": change((copy) => (copy.hours = 9)),
      "run-campaign-files/extra-file-field": change((copy) => (copy.files[0].mtime = 1)),
      "run-campaign-files/next-version": change((copy) => (copy.schema_version = 2)),
      "run-campaign-files/not-synthetic": change((copy) => (copy.data_class = "public")),
      "run-campaign-files/missing-generation": change((copy) => delete copy.generation),
      "run-campaign-files/missing-state": change((copy) => delete copy.state),
      "run-campaign-files/unknown-state": change((copy) => (copy.state = "complete")),
      "run-campaign-files/negative-generation": change((copy) => (copy.generation = -1)),
      "run-campaign-files/run-name-empty": change((copy) => (copy.run_key = "")),
      "run-campaign-files/short-config-hash": change((copy) => (copy.run_config_hash = "a".repeat(63))),
      "run-campaign-files/no-dataset": change((copy) => (copy.dataset_hashes = [])),
      "run-campaign-files/short-dataset-hash": change((copy) => (copy.dataset_hashes = ["b".repeat(63)])),
      "run-campaign-files/no-file": change((copy) => (copy.files = [])),
      "run-campaign-files/fractional-size": change((copy) => (copy.files[0].size = 1.5)),
      "run-campaign-files/uppercase-file-hash": change((copy) => (copy.files[0].sha256 = "A".repeat(64))),
    },
    readerInvalid: {
      "run-campaign-files/datasets-unsorted": change((copy) => copy.dataset_hashes.reverse()),
      "run-campaign-files/dataset-twice": change((copy) => (copy.dataset_hashes = ["b".repeat(64), "b".repeat(64)])),
      "run-campaign-files/files-unsorted": withPaths("pair-tests.json", "campaign.json"),
      "run-campaign-files/file-twice": withPaths("campaign.json", "campaign.json"),
      "run-campaign-files/paths-differ-by-case": withPaths("Campaign.json", "campaign.json"),
      "run-campaign-files/file-is-a-directory": withPaths("shards", "shards/a.jsonl"),
      "run-campaign-files/path-parent-segment": withPaths("shards/../../x.json"),
      "run-campaign-files/path-absolute": withPaths("/campaign.json"),
      "run-campaign-files/lists-itself": withPaths("campaign.json", "files.json"),
      "run-campaign-files/lists-the-lock": withPaths(".lock", "campaign.json"),
      "run-campaign-files/lists-a-log": withPaths("campaign.json", "logs/play.log"),
    },
  };
}
