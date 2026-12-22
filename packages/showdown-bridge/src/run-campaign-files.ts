// The RunCampaignFiles contract: what a finished battle campaign of a run's
// frozen pair left beside the run (`<run>.campaign/files.json`). The campaign
// command writes it last; the results archive reads it. The schema says the
// shape, the reader the rules it cannot say. Messages never quote a path.

import { ajvFor } from "@areneon/schema/ajv";
import runCampaignFilesSchema from "@areneon/schema/contracts/v1/run-campaign-files.schema.json" with { type: "json" };
import type { RunCampaignFiles } from "@areneon/schema/types/v1/run-campaign-files.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { checkListedPaths } from "./run-input-manifest.ts";

export type { RunCampaignFiles };

export class RunCampaignFilesError extends Error {
  override name = "RunCampaignFilesError";
}

const validFiles = ajvFor("contract").compile(runCampaignFilesSchema);

const fail = (message: string): never => {
  throw new RunCampaignFilesError(message);
};

/** What is in the folder beside the listed files: the list, the lock of the command and its logs. */
export const isUnlistedCampaignFile = (path: string): boolean => /^(?:files\.json|\.lock)$|^logs(?:\/|$)/i.test(path);

/** Read a RunCampaignFiles: the schema, then the rules above. Returns a copy. */
export function readRunCampaignFiles(value: unknown): RunCampaignFiles {
  if (!validFiles(value)) throw new RunCampaignFilesError(`invalid RunCampaignFiles: ${JSON.stringify(validFiles.errors)}`);
  const list = structuredClone(value) as unknown as RunCampaignFiles;
  const paths = list.files.map((file) => file.path);
  checkListedPaths(paths, fail);
  if (paths.some(isUnlistedCampaignFile)) fail("the list itself, the lock and the logs are not listed");
  if (list.dataset_hashes.some((hash, at) => at > 0 && hash <= (list.dataset_hashes[at - 1] as string))) fail("dataset hashes must be sorted, each once");
  return list;
}

/** The bytes the list is stored as: its JCS form. */
export const runCampaignFilesBytes = (list: RunCampaignFiles): Uint8Array => new TextEncoder().encode(jcs(list as unknown as Json));
