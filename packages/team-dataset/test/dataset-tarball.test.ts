// A published dataset is opened only after its SHA-256 is checked and its entries are seen to be plain files of one directory.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { DatasetTarballError, extractDatasetTarball } from "../src/dataset-tarball.ts";

const scratch = mkdtempSync(join(tmpdir(), "dataset-tarball-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

/** A tarball of `id/` holding `files`, plus whatever `extra` does to the tree first; returns its path and SHA-256. */
function make(name: string, id: string, files: Record<string, string>, extra?: (dir: string) => void): { file: string; sha: string } {
  const root = join(scratch, name);
  const dir = join(root, id);
  mkdirSync(dir, { recursive: true });
  for (const [file, text] of Object.entries(files)) writeFileSync(join(dir, file), text);
  extra?.(dir);
  const file = join(scratch, `${name}.tar.gz`);
  execFileSync("tar", ["-czf", file, "-C", root, id]);
  return { file, sha: createHash("sha256").update(readFileSync(file)).digest("hex") };
}

const SYNTHETIC = { "manifest.json": JSON.stringify({ data_class: "synthetic" }), "records.dev.jsonl": "{}\n" };

describe("extractDatasetTarball", () => {
  it("extracts a pinned tarball of plain files and returns the dataset directory", () => {
    const { file, sha } = make("good", "ds", SYNTHETIC);
    const dir = extractDatasetTarball(file, sha, "ds", join(scratch, "out-good"));
    expect(readFileSync(join(dir, "records.dev.jsonl"), "utf8")).toBe("{}\n");
  });

  it("refuses a file that is not the pinned one, and a malformed pin", () => {
    const { file, sha } = make("pin", "ds", SYNTHETIC);
    expect(() => extractDatasetTarball(file, "0".repeat(64), "ds", join(scratch, "out-pin"))).toThrow(/SHA-256 differs/);
    expect(() => extractDatasetTarball(file, sha.toUpperCase(), "ds", join(scratch, "out-pin"))).toThrow(DatasetTarballError);
  });

  it("refuses an entry outside the dataset directory, a nested path, a link and a dataset that is not synthetic", () => {
    const other = make("other", "elsewhere", SYNTHETIC);
    expect(() => extractDatasetTarball(other.file, other.sha, "ds", join(scratch, "o1"))).toThrow(/unexpected entry/);
    const nested = make("nested", "ds", SYNTHETIC, (dir) => {
      mkdirSync(join(dir, "sub"));
      writeFileSync(join(dir, "sub", "f"), "x");
    });
    expect(() => extractDatasetTarball(nested.file, nested.sha, "ds", join(scratch, "o2"))).toThrow(/unexpected entry/);
    const linked = make("linked", "ds", SYNTHETIC, (dir) => symlinkSync("/etc/passwd", join(dir, "link")));
    expect(() => extractDatasetTarball(linked.file, linked.sha, "ds", join(scratch, "o3"))).toThrow(/link or special file/);
    const real = make("real", "ds", { ...SYNTHETIC, "manifest.json": JSON.stringify({ data_class: "real" }) });
    expect(() => extractDatasetTarball(real.file, real.sha, "ds", join(scratch, "o4"))).toThrow(/not synthetic/);
  });
});
