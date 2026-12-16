// served-weights.json: the record is made only from checkpoints whose bytes hash to their ids.

import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { GenerationError } from "../src/league-generation.ts";
import { SERVED_WEIGHTS_FILE, servedWeights, writeServedWeights } from "../src/served-weights.ts";

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function store(files: Record<string, string>): string {
  const dir = mkdtempSync(join(tmpdir(), "served-weights-"));
  dirs.push(dir);
  mkdirSync(join(dir, "checkpoints"));
  for (const [id, bytes] of Object.entries(files)) writeFileSync(join(dir, "checkpoints", `${id}.safetensors`), bytes);
  return dir;
}
const idOf = (bytes: string): string => createHash("sha256").update(bytes).digest("hex");

describe("servedWeights", () => {
  it("names the pair whose bytes hash to their ids, and writes it canonically", () => {
    const [a, b] = [idOf("a"), idOf("b")] as [string, string];
    const dir = store({ [a]: "a", [b]: "b" });
    const record = servedWeights(dir, a, b);
    expect(record).toEqual({ format: "served-weights/1", preview: { id: a }, battle: { id: b } });
    writeServedWeights(dir, record);
    expect(JSON.parse(readFileSync(join(dir, SERVED_WEIGHTS_FILE), "utf8"))).toEqual(record);
  });
  it("refuses an id that is not 64 hex digits, a checkpoint that is not stored or cannot be read, and bytes of another id", () => {
    const a = idOf("a");
    const dir = store({ [a]: "other bytes" });
    expect(() => servedWeights(dir, "xyz", a)).toThrow(GenerationError);
    expect(() => servedWeights(dir, "xyz", a)).toThrow(/64 lowercase hex/);
    expect(() => servedWeights(dir, idOf("missing"), a)).toThrow(/cannot be read from the run directory: ENOENT/);
    expect(() => servedWeights(dir, a, a)).toThrow(/hash to another id/);
    const unreadable = store({});
    mkdirSync(join(unreadable, "checkpoints", `${a}.safetensors`));
    expect(() => servedWeights(unreadable, a, a)).toThrow(/cannot be read from the run directory: EISDIR/);
  });
});
