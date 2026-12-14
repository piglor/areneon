import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { GOLDEN_DIR, type RequestFixture } from "../src/golden.ts";
import { decodeRequest, RequestDecodeError } from "../src/index.ts";
import { decodeRequestShared, REQUEST_MEMO_LIMIT } from "../src/request-shared.ts";

const fixture = (file: string): RequestFixture => JSON.parse(readFileSync(join(GOLDEN_DIR, file), "utf8")) as RequestFixture;

describe("decodeRequestShared remembers recent bodies (#1686)", () => {
  const body = (n: number): string => JSON.stringify({ ...fixture("turn.request.json").request, rqid: n + 1 });

  it("decodes a repeated body once and hands out one frozen result that equals decodeRequest's", () => {
    const text = JSON.stringify(fixture("turn.request.json").request);
    const a = decodeRequestShared(text);
    expect(decodeRequestShared(text)).toBe(a);
    expect(a).toEqual(decodeRequest(text));
    expect(decodeRequest(text).request).not.toBe(a.request);
    expect(Object.isFrozen(a) && Object.isFrozen(a.request)).toBe(true);
    expect(Object.isFrozen((a.request.active as unknown[])[0])).toBe(true);
    const preview = decodeRequestShared(JSON.stringify(fixture("preview.request.json").request));
    expect(Object.isFrozen(preview.preview)).toBe(true);
  });

  it("forgets the oldest body past its limit, and never keeps a refused one", () => {
    const first = decodeRequestShared(body(0));
    for (let n = 1; n <= 2 * REQUEST_MEMO_LIMIT; n++) decodeRequestShared(body(n)); // older bodies of other tests go first
    expect(decodeRequestShared(body(0))).not.toBe(first);
    expect(decodeRequestShared(body(2 * REQUEST_MEMO_LIMIT))).toBe(decodeRequestShared(body(2 * REQUEST_MEMO_LIMIT)));
    expect(() => decodeRequestShared("{}")).toThrow(RequestDecodeError);
    expect(() => decodeRequestShared("{}")).toThrow(RequestDecodeError);
  });
});
