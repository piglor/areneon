// The full admission ledger as a Release asset (ADR-031 erratum E31-1, item 6). The ledger (about 70 MB of canonical lines, 6.9 MB
// gzipped) is published as a GitHub Release asset of the repository; the repository commits its routing form and its `admission_hash`.
// A reader that needs the full ledger (the shadow's revocations, `verifyLedger`) downloads the asset and refuses one whose hash is not
// the one named: `admission_hash` is the SHA-256 of the parsed ledger's JCS bytes, so the file's encoding (gzip or plain lines) does
// not matter. Nothing here creates a Release: `packLedgerAsset` writes the files and `releaseCommand` names the command the owner runs.
import { createHash } from "node:crypto";
import { gunzipSync, gzipSync } from "node:zlib";
import { AdmissionError, admissionHash, admissionLines, type BackendAdmission, readAdmissionLines } from "@areneon/differential";

/** The repository the assets are published on. */
export const ASSET_REPO = "piglor/areneon";
/** The most a downloaded asset may be, compressed and decompressed (the provisional ledger is 6.9 MB and 70 MB). */
export const MAX_ASSET_BYTES = 64 * 1024 * 1024;
export const MAX_LEDGER_BYTES = 512 * 1024 * 1024;

export interface AssetLocation {
  repo: string;
  tag: string;
  name: string;
  url: string;
}

/** Where a ledger's asset lives, from nothing but the format and the ledger's hash (so the committed form needs no URL of its own). */
export function assetLocation(format_id: string, admission_hash: string, repo: string = ASSET_REPO): AssetLocation {
  if (!/^[0-9a-f]{64}$/.test(admission_hash) || !/^[a-z0-9]+$/.test(format_id)) throw new AdmissionError("an asset is named by a format id and a SHA-256 hash");
  const tag = `native-battle-ledger-${admission_hash.slice(0, 12)}`;
  const name = `${format_id}.native-battle.admission-${admission_hash.slice(0, 12)}.jsonl.gz`;
  return { repo, tag, name, url: `https://github.com/${repo}/releases/download/${tag}/${name}` };
}

export interface LedgerAsset {
  location: AssetLocation;
  /** The gzip bytes to upload (`gzip -n -9`: no name, no time, so the same ledger gives the same bytes). */
  bytes: Buffer;
  /** SHA-256 of `bytes`: a transport check; the ledger is held to `admission_hash`, never to this. */
  sha256: string;
  admission_hash: string;
}

/** The asset of a ledger. */
export function ledgerAsset(ledger: BackendAdmission, format_id: string, repo: string = ASSET_REPO): LedgerAsset {
  const hash = admissionHash(ledger);
  const bytes = gzipSync(Buffer.from(admissionLines(ledger)), { level: 9 });
  return { location: assetLocation(format_id, hash, repo), bytes, sha256: createHash("sha256").update(bytes).digest("hex"), admission_hash: hash };
}

/** The command the owner runs to publish the asset: this module never runs it (a Release is an external write). */
export function releaseCommand(asset: LedgerAsset, file: string, note: string): string[] {
  const { repo, tag, name } = asset.location;
  return ["gh", "release", "create", tag, `${file}#${name}`, "--repo", repo, "--title", tag, "--notes", note];
}

/** The ledger a downloaded body holds (gzip or plain lines), refused unless its `admission_hash` is the one named. */
export function readLedgerAsset(body: Uint8Array, expected: { admission_hash: string; showdown_commit: string }, caps: { asset: number; ledger: number } = { asset: MAX_ASSET_BYTES, ledger: MAX_LEDGER_BYTES }): BackendAdmission {
  // Compressed input is bounded by the asset cap, plain lines (the real ledger is 70 MB) by the ledger cap.
  const gzip = body[0] === 0x1f && body[1] === 0x8b;
  if (body.length > (gzip ? caps.asset : caps.ledger)) throw new AdmissionError("the downloaded ledger is larger than any ledger this repository publishes");
  let text: string;
  try {
    text = (gzip ? gunzipSync(body, { maxOutputLength: caps.ledger }) : Buffer.from(body)).toString("utf8");
  } catch {
    throw new AdmissionError("the downloaded ledger cannot be read (not gzip, or larger than any ledger this repository publishes)");
  }
  const ledger = readAdmissionLines(text, { showdown_commit: expected.showdown_commit });
  if (admissionHash(ledger) !== expected.admission_hash) throw new AdmissionError("the downloaded ledger is not the one named: its admission_hash differs");
  return ledger;
}

export type Fetch = (url: string, init: { redirect: "follow" }) => Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }>;

/** Download a Release asset of this repository (https from github.com only) and read it as the ledger named by `expected`. */
export async function fetchLedgerAsset(location: AssetLocation, expected: { admission_hash: string; showdown_commit: string }, fetcher: Fetch = fetch): Promise<BackendAdmission> {
  if (!location.url.startsWith(`https://github.com/${location.repo}/releases/download/`)) throw new AdmissionError("a ledger asset is downloaded from a Release of its own repository");
  const response = await fetcher(location.url, { redirect: "follow" });
  if (!response.ok) throw new AdmissionError(`the ledger asset could not be downloaded (HTTP ${response.status})`);
  return readLedgerAsset(new Uint8Array(await response.arrayBuffer()), expected);
}
