// The ShareManifest: one finished share of a ShareOrder, as the machine that
// played it delivers it. The schema checks the shape; the rules the contract
// profile cannot say are checked here, and by the Python twin
// (`areneon_contracts/share_manifest.py`) with the same words:
//   - the paths are safe, sorted and unique, also ignoring case;
//   - a share holds a part of kind `games`;
//   - no game is listed twice, and every list of games is sorted;
//   - the audits compare no more decisions than there are;
//   - the shadow replays only games that were played to an end;
//   - the inference service's fields are given for native play and only then.
// Reader messages are fixed words that quote no path or value. Whether the
// share is the one its order asks for is checked elsewhere.

import { ajvFor } from "@areneon/schema/ajv";
import shareManifestSchema from "@areneon/schema/contracts/v1/share-manifest.schema.json" with { type: "json" };
import type { ShareManifest } from "@areneon/schema/types/v1/share-manifest.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { nodeSha256 } from "./player-channel.ts";
import { checkListedPaths } from "./run-input-manifest.ts";

export type { ShareManifest };
export type SharePart = ShareManifest["parts"][number];

export class ShareManifestError extends Error {
  override name = "ShareManifestError";
}

const validManifest = ajvFor("contract").compile(shareManifestSchema);

const fail = (message: string): never => {
  throw new ShareManifestError(message);
};

/** Lists of which no two may hold one game, each sorted. */
function checkGames(...lists: (readonly number[])[]): void {
  if (lists.some((list) => list.some((game, at) => at > 0 && game < (list[at - 1] as number)))) fail("a list of games must be sorted");
  const all = lists.flat();
  if (new Set(all).size !== all.length) fail("a game is listed twice");
}

function checkNative(outcome: Extract<ShareManifest["play"], { kind: "native" }>, played: ReadonlySet<number>): void {
  const { audit, extra_audit: extra = { checked: 0, mismatched: 0 }, shadow } = outcome;
  if (audit.checked + extra.checked > audit.eligible || audit.mismatched > audit.checked || extra.mismatched > extra.checked) {
    fail("an audit compares no more decisions than there are and finds no more differences than it compares");
  }
  checkGames(shadow.replayed, shadow.reference_limit);
  checkGames(shadow.differing);
  const replayed = new Set(shadow.replayed);
  if (![...shadow.replayed, ...shadow.reference_limit].every((game) => played.has(game)) || !shadow.differing.every((game) => replayed.has(game))) {
    fail("the shadow replays games that were played to an end, and only those can differ");
  }
}

/** Read a ShareManifest: the schema, then the rules above. Returns a copy. */
export function readShareManifest(value: unknown): ShareManifest {
  if (!validManifest(value)) throw new ShareManifestError(`invalid ShareManifest: ${JSON.stringify(validManifest.errors)}`);
  const manifest = structuredClone(value) as unknown as ShareManifest;
  const { games, environment, play } = manifest;
  if (manifest.pair.of_generation >= manifest.generation) fail("the pair that played must be of an earlier generation");
  checkListedPaths(manifest.parts.map((part) => part.path), fail);
  if (!manifest.parts.some((part) => part.kind === "games")) fail("a share holds at least one part of kind games");
  checkGames(games.played, games.forfeited, games.skipped);
  const sets = environment.processor.instruction_sets;
  if (sets.some((set, at) => at > 0 && set <= (sets[at - 1] as string))) fail("instruction_sets must be sorted, each once");
  const native = play.kind === "native";
  if ((environment.graph_config_hash !== undefined) !== native || (environment.r_inv !== undefined) !== native) {
    fail("graph_config_hash and r_inv are given for native play and only then");
  }
  if (play.kind === "native") checkNative(play, new Set(games.played));
  return manifest;
}

/** The bytes the manifest is stored as: its JCS form. */
export const shareManifestBytes = (manifest: ShareManifest): Uint8Array => new TextEncoder().encode(jcs(manifest as unknown as Json));

/** The manifest's hash: SHA-256 of its JCS bytes. */
export const shareManifestHash = (manifest: ShareManifest): Promise<string> => nodeSha256(shareManifestBytes(manifest));
