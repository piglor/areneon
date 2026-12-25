// The ShareOrder: what the machines that play one attempt of one generation
// together must play and check. The schema checks the shape; the rules the
// contract profile cannot say are checked here, and by the Python twin
// (`areneon_contracts/share_order.py`) with the same words:
//   - every share holds a game;
//   - the pair that plays comes from an earlier generation;
//   - the shadow games are games of the plan, sorted, each once.
//
// The hash leaves out the claim: a machine that takes the run over goes on with
// the same order.

import { ajvFor } from "@areneon/schema/ajv";
import shareOrderSchema from "@areneon/schema/contracts/v1/share-order.schema.json" with { type: "json" };
import type { ShareOrder } from "@areneon/schema/types/v1/share-order.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { nodeSha256 } from "./player-channel.ts";

export type { ShareOrder };

export class ShareOrderError extends Error {
  override name = "ShareOrderError";
}

const validOrder = ajvFor("contract").compile(shareOrderSchema);

const fail = (message: string): never => {
  throw new ShareOrderError(message);
};

/** Read a ShareOrder: the schema, then the rules above. Returns a copy. */
export function readShareOrder(value: unknown): ShareOrder {
  if (!validOrder(value)) throw new ShareOrderError(`invalid ShareOrder: ${JSON.stringify(validOrder.errors)}`);
  const order = structuredClone(value) as unknown as ShareOrder;
  if (order.shares > order.games) fail("every share must hold a game: there are more shares than games");
  if (order.pair.of_generation >= order.generation) fail("the pair that plays must be of an earlier generation");
  const shadow = order.play.kind === "native" ? order.play.shadow_games : [];
  if (shadow.some((game, at) => at > 0 && game <= (shadow[at - 1] as number))) fail("shadow_games must be sorted by game, each once");
  if (shadow.some((game) => game >= order.games)) fail("a shadow game must be a game of the plan");
  return order;
}

const bytes = (value: unknown): Uint8Array => new TextEncoder().encode(jcs(value as Json));

/** The bytes the order is stored as: its JCS form, the claim included. */
export const shareOrderBytes = (order: ShareOrder): Uint8Array => bytes(order);

/** The order's hash: SHA-256 of its JCS bytes without the claim. */
export function shareOrderHash(order: ShareOrder): Promise<string> {
  const { claim: _claim, ...hashed } = order;
  return nodeSha256(bytes(hashed));
}

/** The games of one share, in plan order: those whose index leaves `share` when divided by the number of shares. */
export function gamesOfShare(order: Pick<ShareOrder, "games" | "shares">, share: number): number[] {
  if (!Number.isInteger(share) || share < 0 || share >= order.shares) fail("the order has no such share");
  const games: number[] = [];
  for (let game = share; game < order.games; game += order.shares) games.push(game);
  return games;
}
