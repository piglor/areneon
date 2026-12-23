// The RunCampaignFiles contract: what a battle campaign of a run's frozen pair
// left beside the run when it ended, and how it ended
// (`<run>.campaign/files.json`). The campaign command writes it last; the results
// archive reads it, and whoever makes a ledger from the battles. The schema says the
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

/** Whether the same command can go on with the campaign: its files may still grow. */
export const campaignCanGoOn = (list: Pick<RunCampaignFiles, "state">): boolean => list.state === "hours_used" || list.state === "stopped";

/** Refuse every campaign as evidence but one that passed: what failed or was stopped is kept to be looked at, never to admit an engine. */
export function assertCampaignEvidence(list: Pick<RunCampaignFiles, "state">): void {
  if (list.state !== "passed") fail("only a campaign that passed is evidence for a ledger");
}

/** The bytes the list is stored as: its JCS form. */
export const runCampaignFilesBytes = (list: RunCampaignFiles): Uint8Array => new TextEncoder().encode(jcs(list as unknown as Json));
