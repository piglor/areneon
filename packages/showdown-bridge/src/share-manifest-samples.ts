// The ShareManifest's share of the sample corpus (ADR-008 section 2): share 1
// of the ShareOrder samples' 4 (games 1, 5, 9, ... 37 of 40). Placeholders that
// pin a shape: hashes are single repeated digits, sizes and versions of nothing real.

type Cases = Record<string, unknown>;

/* eslint-disable @typescript-eslint/no-explicit-any */
type Rec = Record<string, any>;

const part = (kind: string, format: string, path: string, digit: string): Rec => ({ kind, format, path, size: 10, sha256: digit.repeat(64) });

export function shareManifestSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  const native: Rec = {
    schema_version: 1,
    data_class: "synthetic",
    run_key: "tiny-run",
    generation: 1,
    attempt: 1,
    share: 1,
    order_hash: "f".repeat(64),
    pair: { of_generation: 0, battle: "b".repeat(64), preview: "c".repeat(64) },
    games: { played: [1, 5, 9, 13, 17, 21, 29, 37], forfeited: [25], skipped: [33] },
    parts: [
      part("games", "episode/1", "episodes/a.json", "1"),
      part("games", "episode/1", "episodes/b.json", "2"),
      part("report", "share-report/1", "report.json", "3"),
      part("games", "training-spool/2", "spool/a.jsonl", "4"),
    ],
    environment: {
      processor: { model: "Example CPU @ 2.00GHz", instruction_sets: ["avx2", "avx512f", "fma"] },
      device: {
        kind: "cuda",
        gpu_name: "Example GPU",
        sm_count: 60,
        compute_capability: "8.9",
        driver_version: "13.0",
        cuda_runtime_version: "12.8",
        cublas_version: "12.8.4",
        cudnn_version: "91002",
        cublas_workspace_config: ":4096:8",
      },
      torch_version: "2.9.0+cu128",
      torch_compile: false,
      float32_matmul_precision: "highest",
      matmul_allow_tf32: false,
      cudnn_allow_tf32: false,
      graph_config_hash: "5".repeat(64),
      r_inv: { queries: 256, report_sha256: "6".repeat(64) },
    },
    play: {
      kind: "native",
      audit: { eligible: 200, checked: 30, mismatched: 0 },
      shadow: { replayed: [5], reference_limit: [13], differing: [], steps: 44 },
    },
  };
  const change = (edit: (copy: Rec) => void): Rec => {
    const copy = structuredClone(native);
    edit(copy);
    return copy;
  };
  const path = (value: string): Rec => change((copy) => (copy.parts[1].path = value));
  const valid: Cases = {
    "share-manifest/native": native,
    "share-manifest/native-with-an-extra-audit": change((copy) => (copy.play.extra_audit = { checked: 170, mismatched: 0 })),
    "share-manifest/native-with-the-torch-capability": change((copy) => (copy.environment.processor.torch_capability = "AVX2")),
    "share-manifest/showdown-on-a-cpu": change((copy) => {
      copy.play = { kind: "showdown" };
      copy.environment.device = { kind: "cpu" };
      delete copy.environment.graph_config_hash;
      delete copy.environment.r_inv;
    }),
  };
  const invalid: Cases = {
    "share-manifest/extra-field": change((copy) => (copy.machine = "x")),
    "share-manifest/next-version": change((copy) => (copy.schema_version = 2)),
    "share-manifest/not-synthetic": change((copy) => (copy.data_class = "private-run")),
    "share-manifest/unlabelled": change((copy) => delete copy.data_class),
    "share-manifest/negative-share": change((copy) => (copy.share = -1)),
    "share-manifest/no-order": change((copy) => delete copy.order_hash),
    "share-manifest/no-parts": change((copy) => (copy.parts = [])),
    "share-manifest/other-part-kind": change((copy) => (copy.parts[0].kind = "tensors")),
    "share-manifest/part-without-a-format": change((copy) => delete copy.parts[0].format),
    "share-manifest/fractional-size": change((copy) => (copy.parts[0].size = 1.5)),
    "share-manifest/no-processor": change((copy) => delete copy.environment.processor),
    "share-manifest/no-instruction-sets": change((copy) => (copy.environment.processor.instruction_sets = [])),
    "share-manifest/torch-capability-null": change((copy) => (copy.environment.processor.torch_capability = null)),
    "share-manifest/gpu-without-cublas": change((copy) => delete copy.environment.device.cublas_version),
    "share-manifest/cpu-with-a-gpu-name": change((copy) => (copy.environment.device = { kind: "cpu", gpu_name: "Example GPU" })),
    "share-manifest/native-without-an-audit": change((copy) => delete copy.play.audit),
    "share-manifest/native-without-a-shadow": change((copy) => delete copy.play.shadow),
    "share-manifest/empty-extra-audit": change((copy) => (copy.play.extra_audit = { checked: 0, mismatched: 0 })),
    "share-manifest/no-list-of-skipped-games": change((copy) => delete copy.games.skipped),
  };
  const readerInvalid: Cases = {
    "share-manifest/pair-of-the-same-generation": change((copy) => (copy.pair.of_generation = 1)),
    "share-manifest/path-parent-segment": path("episodes/../b.json"),
    "share-manifest/parts-unsorted": change((copy) => copy.parts.reverse()),
    "share-manifest/paths-differ-by-case": change((copy) => (copy.parts[0].path = "episodes/B.json")),
    "share-manifest/file-is-directory": path("episodes/a.json/b.json"),
    "share-manifest/no-games-part": change((copy) => (copy.parts = [copy.parts[2]])),
    "share-manifest/games-unsorted": change((copy) => copy.games.played.reverse()),
    "share-manifest/game-listed-twice": change((copy) => (copy.games.played[1] = 1)),
    "share-manifest/game-both-played-and-skipped": change((copy) => (copy.games.skipped = [5])),
    "share-manifest/instruction-sets-unsorted": change((copy) => copy.environment.processor.instruction_sets.reverse()),
    "share-manifest/native-without-r-inv": change((copy) => delete copy.environment.r_inv),
    "share-manifest/showdown-with-a-graph": change((copy) => {
      copy.play = { kind: "showdown" };
      delete copy.environment.r_inv;
    }),
    "share-manifest/audit-finds-more-than-it-compares": change((copy) => (copy.play.audit.mismatched = 31)),
    "share-manifest/audits-compare-more-than-there-is": change((copy) => (copy.play.extra_audit = { checked: 171, mismatched: 0 })),
    "share-manifest/extra-audit-finds-more-than-it-compares": change((copy) => (copy.play.extra_audit = { checked: 1, mismatched: 2 })),
    "share-manifest/shadow-games-unsorted": change((copy) => (copy.play.shadow.replayed = [9, 5])),
    "share-manifest/shadow-game-both-replayed-and-not": change((copy) => (copy.play.shadow.reference_limit = [5])),
    "share-manifest/shadow-of-a-forfeited-game": change((copy) => (copy.play.shadow.replayed = [5, 25])),
    "share-manifest/shadow-difference-in-a-game-not-replayed": change((copy) => (copy.play.shadow.differing = [13])),
  };
  return { valid, invalid, readerInvalid };
}
