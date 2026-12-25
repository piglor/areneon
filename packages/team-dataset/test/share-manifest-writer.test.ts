import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { ShareOrder } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { NativeShare } from "../src/native-share.ts";
import { nativeShareManifest, playEnvironment, ShareEnvironmentError, ShareFileError } from "../src/share-manifest-writer.ts";

const hex = (d: string, n = 64): string => d.repeat(n);
/** What `inference-env.json` holds for a GPU and for none. */
const gpu = (): Record<string, unknown> => ({
  gpu_name: "Example GPU",
  sm_count: 60,
  compute_capability: "8.9",
  driver_version: "13.0",
  cuda_runtime_version: "12.8",
  cublas_version: "12.8.4",
  cudnn_version: "91002",
  torch_version: "2.9.0+cu128",
  cublas_workspace_config: ":4096:8",
  matmul_allow_tf32: false,
  cudnn_allow_tf32: false,
  float32_matmul_precision: "highest",
  torch_compile: false,
  graph_config_hash: hex("5"),
  r_inv: { result: "passed", queries: 256, report_sha256: hex("6") },
  processor: { model: "Example CPU", instruction_sets: ["avx2", "fma"], torch_capability: "AVX2" },
});
const cpu = (): Record<string, unknown> => JSON.parse(readFileSync(fileURLToPath(new URL("../../../fixtures/native-loop/inference-env-in-process.json", import.meta.url)), "utf8")) as Record<string, unknown>;

describe("the environment a share reports", () => {
  it("is what the inference service wrote down, without what only says how the machine is run", () => {
    const expected = {
      processor: { model: "Example CPU", instruction_sets: ["avx2", "fma"], torch_capability: "AVX2" },
      device: { kind: "cuda", gpu_name: "Example GPU", sm_count: 60, compute_capability: "8.9", driver_version: "13.0", cuda_runtime_version: "12.8", cublas_version: "12.8.4", cudnn_version: "91002", cublas_workspace_config: ":4096:8" },
      torch_version: "2.9.0+cu128",
      torch_compile: false,
      float32_matmul_precision: "highest",
      matmul_allow_tf32: false,
      cudnn_allow_tf32: false,
      graph_config_hash: hex("5"),
      r_inv: { queries: 256, report_sha256: hex("6") },
    };
    expect(playEnvironment(gpu())).toEqual(expected);
    // A unit with one card reports the same whether the machine has one card or two, and however many workers it runs.
    const served = { transport: "service", host_register: "copy", batching: "mixed" };
    expect(playEnvironment({ ...gpu(), ...served, workers: 4, gpus: 1 })).toEqual(expected);
    expect(playEnvironment({ ...gpu(), ...served, workers: 8, gpus: 2 })).toEqual(expected);
    expect(playEnvironment({ ...gpu(), cublas_workspace_config: null }).device).not.toHaveProperty("cublas_workspace_config");
  });

  it("names no GPU when there is none", () => {
    expect(playEnvironment(cpu())).toMatchObject({ device: { kind: "cpu" }, processor: { model: "Example CPU", instruction_sets: ["avx2", "fma"], torch_capability: "AVX2" } });
  });

  it.each([
    ["the row-invariance check did not pass", { r_inv: { result: "failed", queries: 256, report_sha256: hex("6") } }],
    ["a GPU's libraries are not all known", { cublas_version: null }],
    ["the processor is not known", { processor: undefined }],
    ["the processor is not known", { processor: { model: null, instruction_sets: ["avx2"], torch_capability: "AVX2" } }],
    ["the processor is not known", { processor: { model: "Example CPU", instruction_sets: [], torch_capability: "AVX2" } }],
  ])("is refused when %s", (rule, change) => {
    expect(() => playEnvironment({ ...gpu(), ...change })).toThrow(new ShareEnvironmentError(rule));
  });

  it.each([[null], ["text"], [[]]])("is refused when it is not an object: %j", (value) => {
    expect(() => playEnvironment(value)).toThrow(ShareEnvironmentError);
  });
});

describe("the manifest of a played share", () => {
  let dir: string;
  const files: Record<string, string> = { "episodes/a.json": "{}\n", "features/a.jsonl": "[]\n", "game-rows.jsonl": "{}\n", "spool/a.jsonl": "{}\n", "tensor-digests.jsonl": "{}\n" };
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "areneon-share-manifest-"));
    for (const name of ["episodes", "features", "spool"]) mkdirSync(join(dir, name));
    for (const [path, text] of Object.entries(files)) writeFileSync(join(dir, path), text);
  });
  afterEach(() => rmSync(dir, { recursive: true, force: true }));
  const order: ShareOrder = {
    schema_version: 1,
    data_class: "synthetic",
    run_key: "tiny-run",
    run_config_hash: hex("a"),
    generation: 1,
    attempt: 1,
    pair: { of_generation: 0, battle: hex("b"), preview: hex("c") },
    plan_hash: hex("d"),
    games: 6,
    shares: 2,
    code_commit: hex("1", 40),
    play: { kind: "native", backend_commit: hex("2", 40), admission_hash: hex("e"), audit: { kind: "sampled", stride: 4 }, shadow_games: [0, 2, 4] },
  };
  const played: NativeShare = {
    games: { played: [0, 2], forfeited: [4], skipped: [] },
    audit: { eligible: 20, checked: 8, mismatched: 0 },
    extra_audit: { checked: 12, mismatched: 0 },
    shadow: { replayed: [0, 2], reference_limit: [], differing: [], steps: 9 },
    shadow_report: null,
    forced: new Map(),
  };
  const input = () => ({ order, share: 0, dir, played, environment: playEnvironment(gpu()) });

  it("lists every file with its kind, format, size and hash, in path order", async () => {
    const manifest = await nativeShareManifest(input());
    expect(manifest.parts.map(({ kind, format, path, size }) => [kind, format, path, size])).toEqual([
      ["games", "episode/1", "episodes/a.json", 3],
      ["report", "play-rows/1", "features/a.jsonl", 3],
      ["games", "game-rows/1", "game-rows.jsonl", 3],
      ["games", "training-spool/2", "spool/a.jsonl", 3],
      ["games", "tensor-digests/1", "tensor-digests.jsonl", 3],
    ]);
    expect(manifest).toMatchObject({ share: 0, pair: order.pair, games: played.games, play: { kind: "native", audit: played.audit, extra_audit: played.extra_audit, shadow: played.shadow } });
  });

  it("is not made over a file nobody expects", async () => {
    writeFileSync(join(dir, "notes.txt"), "x");
    await expect(nativeShareManifest(input())).rejects.toThrow(ShareFileError);
  });
});
