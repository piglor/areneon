// A bucket in a directory, for a rehearsal of the results archive without an account: `node --import <this file> run-archive.ts ...` runs the real
// command, client and signature, and only `fetch` is replaced. Like the machine's credential it lists, reads and writes, never overwrites, and
// refuses every delete. STAND_IN_BUCKET names the directory. Any other request than one to the bucket's host fails.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const root = process.env.STAND_IN_BUCKET;
if (root === undefined || root === "") throw new Error("STAND_IN_BUCKET names no directory");

const keys = (): string[] =>
  !existsSync(root)
    ? []
    : readdirSync(root, { recursive: true, withFileTypes: true })
        .filter((entry) => entry.isFile())
        .map((entry) => join(entry.parentPath, entry.name).slice(root.length + 1))
        .sort();

async function answer(request: Request): Promise<Response> {
  const url = new URL(request.url);
  if (!url.hostname.endsWith(".r2.cloudflarestorage.com")) throw new Error("the stand-in bucket serves no other host");
  if (request.headers.get("authorization")?.startsWith("AWS4-HMAC-SHA256 ") !== true) return new Response(null, { status: 401 });
  const key = decodeURIComponent(url.pathname).split("/").slice(2).join("/");
  if (request.method === "DELETE") return new Response(null, { status: 403 });
  if (key === "") {
    const prefix = url.searchParams.get("prefix") ?? "";
    const found = keys().filter((name) => name.startsWith(prefix));
    return new Response(`<ListBucketResult>${found.map((name) => `<Contents><Key>${name}</Key></Contents>`).join("")}<IsTruncated>false</IsTruncated></ListBucketResult>`);
  }
  const file = join(root as string, key);
  if (request.method === "PUT") {
    if (existsSync(file)) return new Response(null, { status: 412 });
    const body = Buffer.from(await request.arrayBuffer());
    if (createHash("sha256").update(body).digest("hex") !== request.headers.get("x-amz-content-sha256")) return new Response(null, { status: 400 });
    mkdirSync(dirname(file), { recursive: true });
    writeFileSync(file, body);
    return new Response(null, { status: 200 });
  }
  if (!existsSync(file)) return new Response(null, { status: 404 });
  const body = readFileSync(file);
  return new Response(request.method === "HEAD" ? null : body, { headers: { "content-length": String(body.length) } });
}

globalThis.fetch = (input, init) => answer(new Request(input, init));
