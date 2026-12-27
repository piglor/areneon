// The RunArchiveIndex's share of the sample corpus (ADR-008 section 2).
// Placeholders that pin a shape: sizes of nothing real, hashes that are single repeated digits.

type Cases = Record<string, unknown>;

/* eslint-disable @typescript-eslint/no-explicit-any */
type Rec = Record<string, any>;
const mutated = (value: unknown, change: (copy: Rec) => void): Rec => {
  const copy = structuredClone(value) as Rec;
  change(copy);
  return copy;
};

const file = (path: string, size: number, digit: string): Rec => ({ path, size, sha256: digit.repeat(64) });
const part = (raw_size: number, digit: string): Rec => ({ sha256: digit.repeat(64), size: 10, raw_size });

export function runArchiveIndexSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  const first: Rec = {
    schema_version: 1,
    data_class: "synthetic",
    run_key: "tiny-run",
    run_config_hash: "a".repeat(64),
    run_records_kept: true,
    generation: 0,
    segment_size: 100,
    codec: { name: "zstd", level: 3, library: "1.5.7" },
    files: [file("generations/g000000/manifest.json", 40, "1"), file("run-config.json", 60, "2")],
    parts: [part(100, "3")],
  };
  const second: Rec = {
    ...first,
    generation: 1,
    previous_index_hash: "b".repeat(64),
    newest_watch_sequence: 3,
    files: [
      file("backend-events.jsonl", 0, "1"),
      file(`checkpoints/${"c".repeat(64)}.safetensors`, 90, "c"),
      file("generations/g000001/episodes/e.json", 20, "3"),
      file("generations/g000001/manifest.json", 40, "4"),
      file("metrics/g000001.json", 5, "5"),
      file("native/g000001.json", 5, "6"),
      file("native/host.json", 10, "e"),
      file("native/ledger-delta.json", 15, "7"),
      file("native/profile.json", 5, "f"),
      file("run-config.json", 60, "2"),
    ],
    parts: [part(100, "8"), part(100, "9"), part(50, "d")],
  };
  const change = (edit: (copy: Rec) => void): Rec => mutated(second, edit);
  const path = (value: string): Rec => change((copy) => (copy.files[2].path = value));
  const late: Rec = mutated(second, (copy) => {
    copy.run_records_kept = false;
    copy.files = copy.files.filter((f: Rec) => !/^(backend-events|native\/[a-z])/.test(f.path) || /^native\/g0/.test(f.path));
    copy.parts = [part(100, "8"), part(100, "9"), part(20, "d")];
  });
  const withoutGames: Rec = change((copy) => {
    copy.files.splice(2, 1);
    copy.parts = [part(100, "8"), part(100, "9"), part(30, "d")];
    copy.left_out = {
      files: [file("generations/g000001/episodes/e.json", 20, "3"), file("generations/g000001/refused-games/game-1-ab.json", 9, "4"), file("generations/g000001/stream.jsonl", 50, "5")],
      refused_games: { refused_choice: 0, wrong_list: 1 },
    };
  });
  const without = (edit: (left: Rec) => void): Rec => mutated(withoutGames, (copy) => edit(copy.left_out as Rec));
  const noGames: Rec = mutated(first, (copy) => (copy.left_out = { files: [], refused_games: { refused_choice: 0, wrong_list: 0 } }));
  const valid: Cases = { "run-archive-index/without-games": withoutGames, "run-archive-index/without-games-first": noGames, "run-archive-index/records-not-kept": late, "run-archive-index/first-generation": first, "run-archive-index/later-generation": second };
  const invalid: Cases = {
    "run-archive-index/extra-field": change((copy) => (copy.note = "x")),
    "run-archive-index/next-version": change((copy) => (copy.schema_version = 2)),
    "run-archive-index/not-synthetic": change((copy) => (copy.data_class = "public")),
    "run-archive-index/unlabelled": change((copy) => delete copy.data_class),
    "run-archive-index/other-codec": change((copy) => (copy.codec.name = "gzip")),
    "run-archive-index/no-raw-size": change((copy) => delete copy.parts[0].raw_size),
    "run-archive-index/oversize-part": change((copy) => (copy.parts[0].size = 268_435_457)),
    "run-archive-index/fractional-size": change((copy) => (copy.files[1].size = 1.5)),
    "run-archive-index/short-part-hash": change((copy) => (copy.parts[0].sha256 = "8".repeat(63))),
    "run-archive-index/negative-generation": change((copy) => (copy.generation = -1)),
    "run-archive-index/records-unsaid": change((copy) => delete copy.run_records_kept),
    "run-archive-index/left-out-uncounted": without((left) => delete left.refused_games),
    "run-archive-index/no-parts": change((copy) => (copy.parts = [])),
  };
  const readerInvalid: Cases = {
    "run-archive-index/path-parent-segment": path("generations/g000001/../e.json"),
    "run-archive-index/path-absolute": path("/generations/g000001/e.json"),
    "run-archive-index/path-backslash": path("generations\\g000001\\e.json"),
    "run-archive-index/files-unsorted": change((copy) => copy.files.reverse()),
    "run-archive-index/duplicate-path": change((copy) => (copy.files[2].path = "generations/g000001/manifest.json")),
    "run-archive-index/paths-differ-by-case": path("generations/g000001/Manifest.json"),
    "run-archive-index/file-is-directory": path("generations/g000001/manifest.json/x"),
    "run-archive-index/file-is-directory-by-case": path("generations/g000001/MANIFEST.json/x"),
    "run-archive-index/other-generation": path("generations/g000000/e.json"),
    "run-archive-index/other-run-file": path("generations.json"),
    "run-archive-index/other-generation-summary": change((copy) => (copy.files[5].path = "native/g000002.json")),
    "run-archive-index/run-record-in-a-directory": change((copy) => (copy.files.find((f: Rec) => f.path === "native/profile.json").path = "native/x/profile.json")),
    "run-archive-index/checkpoint-other-name": path("checkpoints/latest.safetensors"),
    "run-archive-index/no-manifest": path("generations/g000001/manifest.txt"),
    "run-archive-index/no-run-config": change((copy) => copy.files.pop()),
    "run-archive-index/short-segment": change((copy) => ((copy.parts[0].raw_size = 50), (copy.parts[2].raw_size = 100))),
    "run-archive-index/long-last-segment": change((copy) => (copy.parts = [part(100, "8"), part(150, "9")])),
    "run-archive-index/sizes-differ": change((copy) => (copy.parts[2].raw_size = 49)),
    "run-archive-index/records-kept-and-not": change((copy) => (copy.run_records_kept = false)),
    "run-archive-index/first-with-previous": mutated(first, (copy) => (copy.previous_index_hash = "b".repeat(64))),
    "run-archive-index/left-out-learner-state": without((left) => (left.files[1].path = "generations/g000001/learner-1.safetensors")),
    "run-archive-index/left-out-other-generation": without((left) => (left.files[0].path = "generations/g000000/episodes/e.json")),
    "run-archive-index/left-out-unsorted": without((left) => left.files.reverse()),
    "run-archive-index/left-out-unsafe-path": without((left) => (left.files[0].path = "generations/g000001/episodes/../e.json")),
    "run-archive-index/left-out-and-archived": change((copy) => (copy.left_out = { files: [copy.files[2]], refused_games: { refused_choice: 0, wrong_list: 0 } })),
    "run-archive-index/later-without-previous": change((copy) => delete copy.previous_index_hash),
  };
  // `no-manifest` keeps the other rules: the manifest itself is renamed, not joined by a second file.
  (readerInvalid["run-archive-index/no-manifest"] as Rec).files = second.files.map((f: Rec) => (f.path === "generations/g000001/manifest.json" ? { ...f, path: "generations/g000001/manifest.txt" } : f));
  (readerInvalid["run-archive-index/file-is-directory"] as Rec).files = [...second.files.slice(0, 2), ...[second.files[3], { ...second.files[2], path: "generations/g000001/manifest.json/x" }], ...second.files.slice(4)];
  return { valid, invalid, readerInvalid };
}
