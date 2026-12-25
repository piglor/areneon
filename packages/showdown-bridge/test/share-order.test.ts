import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { gamesOfShare, readShareOrder, type ShareOrder, ShareOrderError, shareOrderBytes, shareOrderHash } from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const dir = (kind: string): string => join(SAMPLES_DIR, `v1/share-order/${kind}`);
const load = (kind: string, name: string): ShareOrder => JSON.parse(readFileSync(join(dir(kind), `${name}.json`), "utf8")) as ShareOrder;
const names = (kind: string): string[] => readdirSync(dir(kind)).map((f) => f.slice(0, -5)).sort();

const SHADOW = "shadow_games must be sorted by game, each once";
// The first refusal each reader-invalid sample draws; the Python twin's test holds the same words.
const MESSAGES: Record<string, string> = {
  "more-shares-than-games": "every share must hold a game: there are more shares than games",
  "pair-of-the-same-generation": "the pair that plays must be of an earlier generation",
  "shadow-game-outside-the-plan": "a shadow game must be a game of the plan",
  "shadow-game-twice": SHADOW,
  "shadow-games-unsorted": SHADOW,
};

describe("the ShareOrder reader", () => {
  it("reads every valid sample and hands back a copy", () => {
    expect(names("valid")).toEqual(["native-full-audit", "native-sampled-audit", "showdown"]);
    for (const name of names("valid")) {
      const raw = load("valid", name);
      const order = readShareOrder(raw);
      expect(order).toEqual(raw);
      expect(order).not.toBe(raw);
    }
  });

  it("refuses every invalid sample at the schema", () => {
    for (const name of names("invalid")) expect(() => readShareOrder(load("invalid", name)), name).toThrow("invalid ShareOrder");
  });

  it("holds a message for every reader-invalid sample and refuses it with those words", () => {
    expect(names("reader-invalid")).toEqual(Object.keys(MESSAGES).sort());
    for (const name of names("reader-invalid")) {
      expect(() => readShareOrder(load("reader-invalid", name)), name).toThrow(ShareOrderError);
      expect(() => readShareOrder(load("reader-invalid", name)), name).toThrow(MESSAGES[name] as string);
    }
  });
});

describe("the ShareOrder's hash", () => {
  const order = load("valid", "native-sampled-audit");

  it("leaves out the claim and nothing else", async () => {
    const { claim, ...unclaimed } = order;
    expect(claim).toBe(3);
    const hash = await shareOrderHash(order);
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
    expect(await shareOrderHash(unclaimed)).toBe(hash);
    expect(await shareOrderHash({ ...order, claim: 4 })).toBe(hash);
    expect(shareOrderBytes(order)).not.toEqual(shareOrderBytes(unclaimed));
    const others: ShareOrder[] = [
      { ...order, shares: order.shares + 1 },
      { ...order, attempt: order.attempt + 1 },
      { ...order, code_commit: "9".repeat(40) },
      { ...order, pair: { ...order.pair, battle: "9".repeat(64) } },
      { ...order, play: { ...order.play, audit: { kind: "full" } } as ShareOrder["play"] },
      { ...order, play: { ...order.play, shadow_games: [] } as ShareOrder["play"] },
    ];
    for (const other of others) expect(await shareOrderHash(other)).not.toBe(hash);
  });

  // The Python twin's test pins the same digest.
  it("equals the pinned digest", async () => {
    expect(await shareOrderHash(order)).toBe("3c85dbf27c0a28e47931156c64006c6ef9290060390e33105179e261d91f4bd3");
  });
});

describe("the games of a share", () => {
  it("are those whose index leaves the share as the rest, and the shares together are the plan", () => {
    const order = { games: 11, shares: 4 };
    expect(gamesOfShare(order, 0)).toEqual([0, 4, 8]);
    expect(gamesOfShare(order, 3)).toEqual([3, 7]);
    const all = [0, 1, 2, 3].flatMap((share) => gamesOfShare(order, share));
    expect(all.sort((a, b) => a - b)).toEqual(Array.from({ length: 11 }, (_, game) => game));
    expect(gamesOfShare({ games: 3, shares: 1 }, 0)).toEqual([0, 1, 2]);
  });

  it("refuses a share the order does not have", () => {
    for (const share of [-1, 4, 0.5]) expect(() => gamesOfShare({ games: 11, shares: 4 }, share)).toThrow("the order has no such share");
  });
});
