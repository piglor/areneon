import { afterEach, describe, expect, it, vi } from "vitest";
import { deleteIsDenied, ObjectStoreError } from "../src/index.ts";
import { ENDPOINT, BUCKET, FakeR2, SECRETS, settings } from "./support.ts";

const answer = (status: number) => (): Promise<Response> => Promise.resolve(new Response(status === 204 ? null : SECRETS.join(" "), { status }));

afterEach(() => vi.unstubAllGlobals());

describe("whether a credential is refused a delete", () => {
  it("asks for one delete of the given key", async () => {
    const r2 = new FakeR2();
    r2.override = () => new Response(null, { status: 403 });
    expect(await deleteIsDenied(settings(true), "results/x/delete-probe", { fetch: r2.fetch })).toBe(true);
    expect(r2.seen.map((seen) => [seen.method, seen.url])).toEqual([["DELETE", `${ENDPOINT}/${BUCKET}/results/x/delete-probe`]]);
  });

  it("takes only a refused permission as denied", async () => {
    for (const status of [200, 204, 404]) expect(await deleteIsDenied(settings(), "k", { fetch: answer(status) }), String(status)).toBe(false);
    for (const status of [401, 429, 500]) await expect(deleteIsDenied(settings(), "k", { fetch: answer(status) }), String(status)).rejects.toThrow(ObjectStoreError);
    await expect(deleteIsDenied(settings(), "k", { fetch: () => Promise.reject(new Error(ENDPOINT)) })).rejects.toThrow("could not be reached");
  });

  it("uses the process's own fetch when none is given", async () => {
    vi.stubGlobal("fetch", answer(403));
    expect(await deleteIsDenied(settings(), "k")).toBe(true);
  });
});
