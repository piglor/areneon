// The commands that move the full native-battle ledger between the repository and a Release asset (ADR-031 erratum E31-1, item 6;
// `scripts/native-campaign-ledger-asset.ts`):
//
//   pack  --ledger LEDGER.jsonl --form FORM.jsonl --asset-dir DIR [--format-id ID]
//         reads the full ledger, writes its routing form (the file the repository commits) and its gzip asset into DIR, and prints the
//         release command. It creates no Release: publishing is an external write the owner runs.
//   check --ledger LEDGER.jsonl --form FORM.jsonl
//         holds the committed form to the full ledger.
//   check-new --form FORM.jsonl
//         the check of a new ledger before it is merged: it names what it was made with, and that is this checkout's comparing code
//         (`config/differential/ledger-sources.v1.json`) and reviewed engine builds (`config/differential/native-builds.v1.json`).
//   fetch --form FORM.jsonl --out LEDGER.jsonl [--asset FILE] [--format-id ID]
//         the full ledger the form names: from the Release asset (downloaded, or the given local file), refused unless its
//         admission_hash is the form's.
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { admissionLines, checkRoutingForm, readAdmissionLines, readRoutingForm, routingForm, routingFormLines } from "@areneon/differential";
import { checkMadeWith, ledgerSourcesHash, reviewedBuilds } from "./native-campaign-made-with.ts";
import { assetLocation, type Fetch, fetchLedgerAsset, ledgerAsset, readLedgerAsset, releaseCommand } from "./native-campaign-ledger-asset.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const DEFAULT_FORMAT = ACTIVE_FORMAT;
const OPTIONS = {
  ledger: { type: "string" },
  form: { type: "string" },
  "asset-dir": { type: "string" },
  asset: { type: "string" },
  out: { type: "string" },
  "format-id": { type: "string", default: DEFAULT_FORMAT },
} as const;

export class LedgerAssetUsageError extends Error {
  override name = "LedgerAssetUsageError";
}

export interface LedgerAssetSeams {
  /** The pinned engine commit the ledger must be for. */
  showdown_commit: string;
  fetcher?: Fetch;
  /** The reviewed engine builds (default: the committed list). */
  reviewed_builds?: readonly string[];
}

const need = (name: string, value: string | undefined): string => {
  if (value === undefined) throw new LedgerAssetUsageError(`--${name} is required`);
  return value;
};

export async function runLedgerAsset(argv: readonly string[], seams: LedgerAssetSeams): Promise<Record<string, unknown>> {
  const [command, ...rest] = argv;
  let values: ReturnType<typeof parseArgs<{ options: typeof OPTIONS }>>["values"];
  try {
    values = parseArgs({ args: rest, options: OPTIONS, strict: true }).values;
  } catch (error) {
    throw new LedgerAssetUsageError((error as Error).message);
  }
  const expect = { showdown_commit: seams.showdown_commit };
  const readForm = () => readRoutingForm(readFileSync(need("form", values.form), "utf8"), expect);
  if (command === "pack") {
    const formFile = need("form", values.form);
    const dir = need("asset-dir", values["asset-dir"]);
    const ledger = readAdmissionLines(readFileSync(need("ledger", values.ledger), "utf8"), expect);
    const asset = ledgerAsset(ledger, values["format-id"]);
    const form = routingForm(ledger);
    const formText = routingFormLines(form);
    writeFileSync(formFile, formText);
    mkdirSync(dir, { recursive: true });
    const file = join(dir, asset.location.name);
    writeFileSync(file, asset.bytes);
    const note = `The full admission ledger ${asset.admission_hash} (canonical lines, gzip). Its routing form is committed in the repository; a reader refuses a download whose admission_hash differs.`;
    return { admission_hash: asset.admission_hash, asset: file, asset_sha256: asset.sha256, asset_bytes: asset.bytes.length, form: formFile, form_bytes: Buffer.byteLength(formText), entities: form.entities.length, unadmitted_pairs: form.unadmitted_pairs.length, release_command: releaseCommand(asset, file, note) };
  }
  if (command === "check") {
    const ledger = readAdmissionLines(readFileSync(need("ledger", values.ledger), "utf8"), expect);
    const form = readForm();
    checkRoutingForm(form, ledger);
    return { ok: true, admission_hash: form.admission_hash };
  }
  if (command === "check-new") {
    const form = readForm();
    checkMadeWith(form.made_with, { sources_sha256: ledgerSourcesHash(ROOT), builds: seams.reviewed_builds ?? reviewedBuilds(ROOT, form.backend.backend_commit) });
    return { ok: true, admission_hash: form.admission_hash, made_with: form.made_with };
  }
  if (command === "fetch") {
    const outFile = need("out", values.out);
    const form = readForm();
    const named = { admission_hash: form.admission_hash, showdown_commit: seams.showdown_commit };
    const ledger = values.asset !== undefined ? readLedgerAsset(readFileSync(values.asset), named) : await fetchLedgerAsset(assetLocation(values["format-id"], form.admission_hash), named, seams.fetcher);
    checkRoutingForm(form, ledger);
    writeFileSync(outFile, admissionLines(ledger));
    return { ok: true, admission_hash: form.admission_hash, out: outFile };
  }
  throw new LedgerAssetUsageError("the commands are pack, check, check-new and fetch");
}
