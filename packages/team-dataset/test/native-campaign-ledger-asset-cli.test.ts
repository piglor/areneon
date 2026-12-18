// The ledger asset commands: pack, check and fetch, on a temp directory and the corpus's battle-step ledger. No Release is created.
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { admissionHash, admissionLines, readBackendAdmission, routingFormLines, routingForm } from "@areneon/differential";
import { beforeAll, describe, expect, it } from "vitest";
import { LedgerAssetUsageError, runLedgerAsset } from "../src/native-campaign-ledger-asset-cli.ts";
import { ledgerAsset } from "../src/native-campaign-ledger-asset.ts";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";

const PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa";
const SAMPLE = new URL("../../../fixtures/contracts/v1/backend-admission/valid/battle-step-provisional.json", import.meta.url);
const ledger = () => readBackendAdmission(JSON.parse(readFileSync(SAMPLE, "utf8")), { showdown_commit: PIN });
let dir: string;
let ledgerFile: string;
let formFile: string;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "ledger-asset-"));
  ledgerFile = join(dir, "ledger.jsonl");
  formFile = join(dir, "form.jsonl");
  writeFileSync(ledgerFile, admissionLines(ledger()));
});
const run = (...argv: string[]) => runLedgerAsset(argv, { showdown_commit: PIN });

describe("pack", () => {
  it("writes the routing form and the asset and prints the release command without running it", async () => {
    const out = await run("pack", "--ledger", ledgerFile, "--form", formFile, "--asset-dir", join(dir, "asset"));
    expect(out.admission_hash).toBe(admissionHash(ledger()));
    expect(readFileSync(formFile, "utf8")).toBe(routingFormLines(routingForm(ledger())));
    const expectedAsset = ledgerAsset(ledger(), ACTIVE_FORMAT);
    expect(readFileSync(out.asset as string).equals(expectedAsset.bytes)).toBe(true);
    expect(out.release_command).toEqual(expect.arrayContaining(["gh", "release", "create", expectedAsset.location.tag, "--repo", "piglor/areneon"]));
    expect(out.form_bytes).toBeLessThan(readFileSync(ledgerFile).length);
  });
});

describe("check and fetch", () => {
  it("holds the form to the ledger", async () => {
    await run("pack", "--ledger", ledgerFile, "--form", formFile, "--asset-dir", join(dir, "asset"));
    expect(await run("check", "--ledger", ledgerFile, "--form", formFile)).toEqual({ ok: true, admission_hash: admissionHash(ledger()) });
    const other = join(dir, "other.jsonl");
    writeFileSync(other, admissionLines(readBackendAdmission({ ...ledger(), audits: ["a".repeat(64), "b".repeat(64), "d".repeat(64)] }, { showdown_commit: PIN })));
    await expect(run("check", "--ledger", other, "--form", formFile)).rejects.toThrow("admission_hash");
  });
  it("fetches from a local asset or a download, and writes the ledger only if its hash is the form's", async () => {
    await run("pack", "--ledger", ledgerFile, "--form", formFile, "--asset-dir", join(dir, "asset"));
    const asset = ledgerAsset(ledger(), ACTIVE_FORMAT);
    const out = join(dir, "back.jsonl");
    await run("fetch", "--form", formFile, "--out", out, "--asset", join(dir, "asset", asset.location.name));
    expect(readFileSync(out, "utf8")).toBe(readFileSync(ledgerFile, "utf8"));
    const out2 = join(dir, "back2.jsonl");
    const body = asset.bytes;
    await runLedgerAsset(["fetch", "--form", formFile, "--out", out2], { showdown_commit: PIN, fetcher: async () => ({ ok: true, status: 200, arrayBuffer: async () => body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength) as ArrayBuffer }) });
    expect(readFileSync(out2, "utf8")).toBe(readFileSync(ledgerFile, "utf8"));
    const wrong = join(dir, "wrong.jsonl");
    writeFileSync(wrong, admissionLines(readBackendAdmission({ ...ledger(), audits: ["a".repeat(64), "b".repeat(64), "d".repeat(64)] }, { showdown_commit: PIN })));
    const bad = join(dir, "never.jsonl");
    await expect(run("fetch", "--form", formFile, "--out", bad, "--asset", wrong)).rejects.toThrow("admission_hash differs");
    expect(() => readFileSync(bad)).toThrow();
  });
});

describe("usage", () => {
  it("names the commands and the options it needs", async () => {
    await expect(run("push")).rejects.toThrow(LedgerAssetUsageError);
    await expect(run("pack", "--ledger", ledgerFile)).rejects.toThrow("--form is required");
    await expect(run("check", "--form", formFile)).rejects.toThrow("--ledger is required");
    await expect(run("pack", "--unknown")).rejects.toThrow(LedgerAssetUsageError);
    await expect(run("fetch", "--form", formFile, "--asset", join(dir, "asset", ledgerAsset(ledger(), ACTIVE_FORMAT).location.name))).rejects.toThrow("--out is required");
    const untouched = join(dir, "untouched.jsonl");
    await expect(run("pack", "--ledger", ledgerFile, "--form", untouched)).rejects.toThrow("--asset-dir is required");
    expect(() => readFileSync(untouched)).toThrow();
    // fetch validates --out before it reads or downloads anything
    let downloads = 0;
    await expect(runLedgerAsset(["fetch", "--form", formFile], { showdown_commit: PIN, fetcher: async () => { downloads += 1; throw new Error("no"); } })).rejects.toThrow("--out is required");
    expect(downloads).toBe(0);
  });
});
