// The ShareManifest of a share `playNativeShare` has finished: what the machine is, as the inference service wrote it down, and every file of the share.
import { join } from "node:path";
import { readShareManifest, shareOrderHash, type ShareManifest, type ShareOrder } from "@areneon/showdown-bridge";
import type { NativeShare } from "./native-share.ts";
import { digest, filesUnder } from "./share-checks.ts";

type Environment = ShareManifest["environment"];
type Part = ShareManifest["parts"][number];

/** This machine may play no share: what its numbers depend on is not known, or its results depend on how rows are batched. */
export class ShareEnvironmentError extends Error {
  override name = "ShareEnvironmentError";
  constructor(rule: string) {
    super(`this machine plays no share: ${rule}`);
  }
}

/** The share's directory holds a file its player does not write. */
export class ShareFileError extends Error {
  override name = "ShareFileError";
  constructor() {
    super("the share's directory holds a file that is not one of a share");
  }
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const DEVICE = ["gpu_name", "sm_count", "compute_capability", "driver_version", "cuda_runtime_version", "cublas_version", "cudnn_version"] as const;

/** The environment of a share from the parsed `inference-env.json`, for games the inference service played. */
export function playEnvironment(file: unknown): Environment {
  if (!isObject(file)) throw new ShareEnvironmentError("the environment file is not an object");
  const { r_inv: rInv } = file;
  if (!isObject(rInv) || rInv.result !== "passed") throw new ShareEnvironmentError("the row-invariance check did not pass");
  return { ...machineEnvironment(file), graph_config_hash: file.graph_config_hash, r_inv: { queries: rInv.queries, report_sha256: rInv.report_sha256 } } as Environment;
}

/**
 * What of it does not come from the inference service: the environment of a share played on Showdown. How the service is run (its workers, the cards the
 * machine has, its transport) is left out: it must not change a number, and machines that differ in it play for the same run. The values themselves are
 * checked by `readShareManifest`.
 */
export function machineEnvironment(file: unknown): Environment {
  if (!isObject(file)) throw new ShareEnvironmentError("the environment file is not an object");
  const { processor, gpu_name: gpu, cublas_workspace_config: workspace } = file;
  if (!isObject(processor) || typeof processor.model !== "string" || !Array.isArray(processor.instruction_sets) || processor.instruction_sets.length === 0) {
    throw new ShareEnvironmentError("the processor is not known");
  }
  const known = gpu !== null;
  if (known && DEVICE.some((field) => file[field] === null || file[field] === undefined)) throw new ShareEnvironmentError("a GPU's libraries are not all known");
  const device = known ? { kind: "cuda", ...Object.fromEntries(DEVICE.map((field) => [field, file[field]])), ...(typeof workspace === "string" ? { cublas_workspace_config: workspace } : {}) } : { kind: "cpu" };
  return {
    processor: { model: processor.model, instruction_sets: processor.instruction_sets, ...(typeof processor.torch_capability === "string" ? { torch_capability: processor.torch_capability } : {}) },
    device,
    torch_version: file.torch_version,
    torch_compile: file.torch_compile,
    float32_matmul_precision: file.float32_matmul_precision,
    matmul_allow_tf32: file.matmul_allow_tf32,
    cudnn_allow_tf32: file.cudnn_allow_tf32,
  } as Environment;
}

/** The files a share's player writes. The play-time rows are also in the training examples, so two copies are not compared by them. */
const FILES: readonly [RegExp, Part["kind"], string][] = [
  [/^episodes\/[^/]+\.json$/, "games", "episode/1"],
  [/^spool\/[^/]+\.jsonl$/, "games", "training-spool/2"],
  [/^game-rows\.jsonl$/, "games", "game-rows/1"],
  [/^tensor-digests\.jsonl$/, "games", "tensor-digests/1"],
  [/^written-seats\.jsonl$/, "games", "written-seats/1"],
  [/^shadow-evidence\.jsonl$/, "games", "shadow-evidence/1"],
  [/^unfeatured-games\.jsonl$/, "games", "unfeatured-games/1"],
  [/^refused-games\/[^/]+\.json$/, "games", "refused-game/1"],
  [/^rescore-priors\/[^/]+\.jsonl$/, "report", "native-priors/1"],
  [/^features\//, "report", "play-rows/1"],
];

async function partOf(dir: string, path: string): Promise<Part> {
  const found = FILES.find(([pattern]) => pattern.test(path));
  if (found === undefined) throw new ShareFileError();
  const [, kind, format] = found;
  return { kind, format, path, ...(await digest(join(dir, path))) };
}

/** The manifest of a finished share, read back by its reader. It is to be stored last, beside the share's files and not among them. */
export async function nativeShareManifest(input: { order: ShareOrder; share: number; dir: string; played: NativeShare | Pick<NativeShare, "games">; environment: Environment }): Promise<ShareManifest> {
  const { order, share, dir, played, environment } = input;
  const parts: Part[] = [];
  for (const path of filesUnder(dir).sort((a, b) => (a < b ? -1 : 1))) parts.push(await partOf(dir, path));
  const native = "audit" in played;
  // Nothing of an attempt on Showdown went through the inference service.
  const { graph_config_hash: _graph, r_inv: _gate, ...withoutService } = environment;
  return readShareManifest({
    schema_version: 1,
    data_class: "synthetic",
    run_key: order.run_key,
    generation: order.generation,
    attempt: order.attempt,
    share,
    order_hash: await shareOrderHash(order),
    pair: order.pair,
    games: played.games,
    parts,
    environment: native ? environment : withoutService,
    play: native ? { kind: "native", audit: played.audit, ...(played.extra_audit === undefined ? {} : { extra_audit: played.extra_audit }), shadow: played.shadow } : { kind: "showdown" },
  });
}
