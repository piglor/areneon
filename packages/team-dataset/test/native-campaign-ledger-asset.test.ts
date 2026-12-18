// The full ledger as a Release asset (ADR-031 erratum E31-1, item 6): the writer, the hash-checked reader and the release command.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { admissionHash, admissionLines, type BackendAdmission, readBackendAdmission } from "@areneon/differential";
import { describe, expect, it } from "vitest";
import { assetLocation, fetchLedgerAsset, ledgerAsset, MAX_ASSET_BYTES, MAX_LEDGER_BYTES, readLedgerAsset, releaseCommand } from "../src/native-campaign-ledger-asset.ts";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";

const PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa";
const SAMPLE = new URL("../../../fixtures/contracts/v1/backend-admission/valid/battle-step-provisional.json", import.meta.url);
const ledger = (): BackendAdmission => readBackendAdmission(JSON.parse(readFileSync(SAMPLE, "utf8")), { showdown_commit: PIN });
const FORMAT = ACTIVE_FORMAT;

describe("where an asset lives", () => {
  it("follows from the format and the ledger's hash alone", () => {
    const hash = admissionHash(ledger());
    expect(assetLocation(FORMAT, hash)).toEqual({
      repo: "piglor/areneon",
      tag: `native-battle-ledger-${hash.slice(0, 12)}`,
      name: `${FORMAT}.native-battle.admission-${hash.slice(0, 12)}.jsonl.gz`,
      url: `https://github.com/piglor/areneon/releases/download/native-battle-ledger-${hash.slice(0, 12)}/${FORMAT}.native-battle.admission-${hash.slice(0, 12)}.jsonl.gz`,
    });
    expect(() => assetLocation(FORMAT, "abc")).toThrow("named by");
    expect(() => assetLocation("a b", hash)).toThrow("named by");
  });
});

describe("the writer", () => {
  it("gives the same bytes for the same ledger and names the hash and the transport checksum", () => {
    const a = ledgerAsset(ledger(), FORMAT);
    const b = ledgerAsset(ledger(), FORMAT);
    expect(a.bytes.equals(b.bytes)).toBe(true);
    expect(a.admission_hash).toBe(admissionHash(ledger()));
    expect(a.sha256).toBe(createHash("sha256").update(a.bytes).digest("hex"));
    expect(a.bytes[0]).toBe(0x1f);
  });
  it("names the command the owner runs, and no more", () => {
    const asset = ledgerAsset(ledger(), FORMAT);
    expect(releaseCommand(asset, "/tmp/a.gz", "note")).toEqual(["gh", "release", "create", asset.location.tag, `/tmp/a.gz#${asset.location.name}`, "--repo", "piglor/areneon", "--title", asset.location.tag, "--notes", "note"]);
  });
});

describe("the hash-checked reader", () => {
  const expected = () => ({ admission_hash: admissionHash(ledger()), showdown_commit: PIN });
  it("reads a gzip asset and plain lines back to the ledger", () => {
    expect(readLedgerAsset(ledgerAsset(ledger(), FORMAT).bytes, expected())).toEqual(ledger());
    expect(readLedgerAsset(Buffer.from(admissionLines(ledger())), expected())).toEqual(ledger());
  });
  it("refuses a ledger whose hash is not the one named, even a valid one", () => {
    const other = structuredClone(ledger()) as BackendAdmission & { audits: string[] };
    other.audits = ["a".repeat(64), "b".repeat(64), "d".repeat(64)];
    expect(() => readLedgerAsset(Buffer.from(admissionLines(readBackendAdmission(other, { showdown_commit: PIN }))), expected())).toThrow("admission_hash differs");
  });
  it("refuses bytes that are not a ledger, another pin and a body past the cap", () => {
    expect(() => readLedgerAsset(gzipSync("not a ledger\n"), expected())).toThrow("not JSON");
    expect(() => readLedgerAsset(Buffer.from([0x1f, 0x8b, 1, 2, 3]), expected())).toThrow("cannot be read");
    expect(() => readLedgerAsset(Buffer.from(admissionLines(ledger())), { ...expected(), showdown_commit: "0".repeat(40) })).toThrow("another pinned engine");
    expect(MAX_ASSET_BYTES).toBeLessThan(MAX_LEDGER_BYTES);
  });
  it("bounds compressed input by the asset cap and plain lines by the ledger cap (the real plain ledger is 70 MB, above the asset cap)", () => {
    const caps = { asset: 100, ledger: 1000 };
    const plain = Buffer.from(admissionLines(ledger()));
    expect(plain.length).toBeGreaterThan(caps.ledger);
    expect(() => readLedgerAsset(plain, expected(), caps)).toThrow("larger than any ledger");
    const gz = ledgerAsset(ledger(), FORMAT).bytes;
    expect(gz.length).toBeGreaterThan(caps.asset);
    expect(() => readLedgerAsset(gz, expected(), { asset: caps.asset, ledger: 1e9 })).toThrow("larger than any ledger");
    // a plain body above the compressed cap is not refused for its size
    expect(readLedgerAsset(plain, expected(), { asset: caps.asset, ledger: 1e9 })).toEqual(ledger());
    // the compressed body inflating past the ledger cap is refused while inflating
    expect(() => readLedgerAsset(gz, expected(), { asset: 1e9, ledger: 1000 })).toThrow("cannot be read");
  });
});

describe("the download", () => {
  const expected = () => ({ admission_hash: admissionHash(ledger()), showdown_commit: PIN });
  const location = () => assetLocation(FORMAT, expected().admission_hash);
  const answer = (body: Uint8Array, status = 200) => async () => ({ ok: status === 200, status, arrayBuffer: async () => body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength) as ArrayBuffer });
  it("fetches the named asset and returns the ledger", async () => {
    const seen: string[] = [];
    const got = await fetchLedgerAsset(location(), expected(), async (url, init) => {
      seen.push(url, init.redirect);
      return answer(ledgerAsset(ledger(), FORMAT).bytes)();
    });
    expect(got).toEqual(ledger());
    expect(seen).toEqual([location().url, "follow"]);
  });
  it("refuses a failed download, a body of another ledger and a URL outside the repository's Releases", async () => {
    await expect(fetchLedgerAsset(location(), expected(), answer(new Uint8Array(), 404))).rejects.toThrow("HTTP 404");
    await expect(fetchLedgerAsset(location(), expected(), answer(gzipSync("x\n")))).rejects.toThrow("not JSON");
    await expect(fetchLedgerAsset({ ...location(), url: "https://example.com/x.gz" }, expected(), answer(new Uint8Array()))).rejects.toThrow("Release of its own repository");
  });
  it("uses the global fetch by default (no network is opened here: the URL check comes first)", async () => {
    await expect(fetchLedgerAsset({ ...location(), url: "http://github.com/x" }, expected())).rejects.toThrow("Release of its own repository");
  });
});
