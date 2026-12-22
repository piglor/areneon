import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import * as index from "../src/index.ts";
import { R2ObjectRemover } from "../src/remover.ts";
import { BUCKET, ENDPOINT, FakeR2, LAYOUT, objectKey, SECRETS, settings } from "./support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const SKIP = new Set(["node_modules", "dist", "vendor", "fixtures", ".tmp", ".git", ".venv", "coverage"]);
const sources = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return SKIP.has(entry.name) ? [] : sources(path);
    return /\.ts$/.test(entry.name) && !entry.name.endsWith(".test.ts") ? [relative(ROOT, path)] : [];
  });
const answering = (status: number): R2ObjectRemover => new R2ObjectRemover(settings(), LAYOUT, { fetch: () => Promise.resolve(new Response(status === 204 ? null : SECRETS.join(" "), { status })) });

describe("the object remover", () => {
  it("asks for the delete of one admitted key", async () => {
    const r2 = new FakeR2();
    r2.override = () => new Response(null, { status: 204 });
    expect(await new R2ObjectRemover(settings(), LAYOUT, { fetch: r2.fetch }).remove(objectKey("a"))).toBe(true);
    expect(r2.seen.map((seen) => [seen.method, seen.url])).toEqual([["DELETE", `${ENDPOINT}/${BUCKET}/objects/a`]]);
    await expect(new R2ObjectRemover(settings(), LAYOUT).remove("elsewhere")).rejects.toThrow("not part of this store's layout");
  });

  it("says whether the object is gone or kept, and fails on anything else in fixed words", async () => {
    for (const [status, gone] of [[204, true], [200, true], [404, true], [403, false], [409, false]] as const) expect(await answering(status).remove(objectKey("a")), String(status)).toBe(gone);
    for (const [status, words] of [[401, "refused the credentials"], [500, "could not be reached"], [418, "answered with an error"]] as const) await expect(answering(status).remove(objectKey("a"))).rejects.toThrow(words);
  });

  it("is outside the package's index and is imported by the owner's delete command only", () => {
    expect(Object.keys(index).filter((name) => /remov|sendDelete/i.test(name))).toEqual([]);
    const files = sources(join(ROOT, "packages")).filter((file) => /object-store\/remover|\.\/remover\.ts|\bsendDelete\b/.test(readFileSync(join(ROOT, file), "utf8")));
    expect(files.sort()).toEqual(["packages/object-store/src/r2-client.ts", "packages/object-store/src/remover.ts", "packages/team-dataset/scripts/run-archive-delete.ts", "packages/team-dataset/src/run-archive-delete.ts"]);
  });
});
