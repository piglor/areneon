import { existsSync, linkSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readShareFailure, readShareManifest, readShareOrder } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { localExchange, type ShareExchange } from "../src/share-exchange.ts";
import { issueShare, ShareIssueTakenError, ShareStopError } from "../src/share-issues.ts";
import { root as repository } from "./native-share-support.ts";

const sample = (path: string): Record<string, unknown> => JSON.parse(readFileSync(repository(`fixtures/contracts/v1/${path}.json`), "utf8")) as Record<string, unknown>;
const manifest = (change: object = {}) => readShareManifest({ ...sample("share-manifest/valid/native"), ...change });
const failure = (change: object = {}) => readShareFailure({ ...sample("share-failure/valid/host-failure"), ...change });

let root: string;
let exchange: ShareExchange;
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "areneon-exchange-"));
  exchange = localExchange(root);
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

describe("the exchange directory", () => {
  it("keeps the first order of an attempt, whoever asks", () => {
    const order = readShareOrder(sample("share-order/valid/native-full-audit"));
    expect(exchange.order(order)).toEqual(order);
    expect(localExchange(root).order({ ...order, shares: order.shares + 1 })).toEqual(order);
    const next = { ...order, attempt: order.attempt + 1 };
    expect(exchange.order(next)).toEqual(next);
  });

  it("leaves a stored record alone when a killed writer left it a second name", () => {
    const order = readShareOrder(sample("share-order/valid/native-full-audit"));
    exchange.order(order);
    const stored = join(root, "orders", String(order.generation), `${order.attempt}.json`);
    linkSync(stored, `${stored}.${process.pid}.partial`);
    expect(exchange.order({ ...order, shares: order.shares + 1 })).toEqual(order);
  });

  it("counts how often a share was given out, also for a launcher that starts again", async () => {
    const order = { generation: 3, attempt: 1 };
    expect(await issueShare(exchange.issues, order, 0, "lost")).toMatchObject({ n: 0, reason: "first" });
    for (let lost = 1; lost < 5; lost++) expect(await issueShare(localExchange(root).issues, order, 0, "lost")).toMatchObject({ n: lost, reason: "lost" });
    await expect(issueShare(exchange.issues, order, 0, "lost")).rejects.toThrow(ShareStopError);
    const taken = { read: () => Promise.resolve([]), add: exchange.issues.add };
    await expect(issueShare(taken, order, 0, "lost")).rejects.toThrow(ShareIssueTakenError);
  });

  it("takes a share for finished only when its manifest is there", () => {
    const order = readShareOrder(sample("share-order/valid/native-full-audit"));
    const made = manifest({ generation: order.generation, attempt: order.attempt, share: 0 });
    const copy = { generation: order.generation, attempt: order.attempt, share: 0, n: 0 };
    const files = exchange.files(copy);
    expect(existsSync(files)).toBe(false);
    mkdirSync(files);
    writeFileSync(join(files, "..", "manifest.json.1.partial"), "{");
    expect(exchange.settled(order, 0)).toBe(false);
    expect(exchange.finished(order).size).toBe(0);
    exchange.finish(copy, made);
    expect(exchange.settled(order, 0)).toBe(true);
    expect(exchange.settled(order, 1)).toBe(false);
    expect(exchange.finished(order)).toEqual(new Map([[0, { manifest: made, dir: files }]]));
    expect(() => exchange.finish(copy, made)).toThrow(ShareStopError);
  });

  it("accepts a second copy that is equal, also when its report differs, and stops at one that is not", () => {
    const order = readShareOrder(sample("share-order/valid/native-full-audit"));
    const made = manifest({ generation: order.generation, attempt: order.attempt, share: 0 });
    const put = (n: number, change: object = {}): void => {
      const copy = { generation: order.generation, attempt: order.attempt, share: 0, n };
      exchange.files(copy);
      exchange.finish(copy, readShareManifest({ ...made, ...change }));
    };
    put(1);
    put(3, { play: { ...made.play, extra_audit: { checked: 5, mismatched: 0 } } });
    expect(exchange.finished(order).get(0)?.dir).toBe(exchange.files({ ...order, share: 0, n: 1 }));
    put(4, { parts: made.parts.map((part, at) => (at === 0 ? { ...part, sha256: "f".repeat(64) } : part)) });
    expect(() => exchange.finished(order)).toThrow("two copies of a share differ");
  });

  it("keeps the first failure of a share by each rule for good and lists those of every attempt", () => {
    const first = failure({ generation: 2, attempt: 1, share: 1 });
    const second = failure({ generation: 2, attempt: 2, share: 0, rule: "other" });
    expect(exchange.failures(2)).toEqual([]);
    exchange.fail(second);
    exchange.fail(first);
    exchange.fail({ ...first, order_hash: "b".repeat(64) });
    const beside = { ...first, rule: "tensor_difference" } as const; // found when the share was replayed
    exchange.fail(beside);
    exchange.fail(failure({ generation: 3, attempt: 1, share: 0 }));
    expect(exchange.failures(2)).toEqual([first, beside, second]);
    expect(exchange.settled(first, 1)).toBe(true);
    expect(readdirSync(join(root, "failed", "2", "1"))).toEqual(["1"]); // no partial file stays
  });

  it("hands on the games replayed after their share was finished", () => {
    const copy = { generation: 2, attempt: 1, share: 1, n: 1 };
    expect(exchange.replays(copy)).toBeUndefined();
    const replays = [{ evidence: { game: "game-1" }, episodes: ["a"] }] as never;
    exchange.replayed(copy, replays);
    expect(exchange.replays(copy)).toEqual(replays);
  });

  it("does not take a write that failed for one that found the place taken", () => {
    writeFileSync(join(root, "orders"), "");
    expect(() => exchange.order(readShareOrder(sample("share-order/valid/showdown")))).toThrow();
  });
});
