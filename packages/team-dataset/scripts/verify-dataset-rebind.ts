// The dataset rebind verifier (Redmine #1636). Two steps, run by .github/workflows/dataset-rebind.yml:
//   facts   --dir D --format F --showdown SHOWDOWN_DIR --commit SHA --out FACTS.json
//             re-read every team of the dataset under the Showdown checkout at SHA (any pin, built) and write what it says
//   compare --old OLD.json --new NEW.json [--dataset-hash H] [--declare-differences] --out RECORD.json
//             prove the two pins' facts identical and write the record body (no approval)
//   approve-for-test --record RECORD.json --out-dir DIR
//             write the record, approved with a placeholder journal, into DIR: for the workflow's end-to-end read only. It is
//             not the owner's approval (the committed record stays unapproved) and a record it writes is never committed
//   check   --record RECORD.json --committed config/identity/dataset-rebind-*.json
//             the committed record equals the verified one in everything but its approval
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { jcs, loadEngine, readTeamLabelSet } from "@areneon/showdown-bridge";
import { type DatasetRebind, rebindSha256 } from "../src/dataset-rebind.ts";
import { collectPinFacts, compareFacts, type PinFacts, rebindFileName } from "../src/dataset-rebind-verify.ts";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const read = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));
const strip = (record: Record<string, unknown>): string => {
  const { approval: _approval, ...content } = record;
  return jcs(content as never);
};

try {
  const [command, ...rest] = process.argv.slice(2);
  const { values } = parseArgs({
    args: rest,
    strict: true,
    options: {
      dir: { type: "string" },
      format: { type: "string" },
      showdown: { type: "string" },
      commit: { type: "string" },
      out: { type: "string" },
      old: { type: "string" },
      new: { type: "string" },
      "dataset-hash": { type: "string" },
      "declare-differences": { type: "boolean" },
      record: { type: "string" },
      committed: { type: "string" },
      "out-dir": { type: "string" },
    },
  });
  const need = <T>(value: T | undefined, name: string): T => (value === undefined ? (() => { throw new Error(`--${name} is required`); })() : value);
  if (command === "facts") {
    const format = need(values.format, "format");
    const engine = loadEngine(resolve(need(values.showdown, "showdown")), need(values.commit, "commit"));
    const labelSet = readTeamLabelSet(read(join(ROOT, "config/teams", format, "labels.json")));
    const facts = collectPinFacts(engine, need(values.dir, "dir"), format, labelSet);
    writeFileSync(need(values.out, "out"), `${JSON.stringify(facts)}\n`);
    console.log(`facts under ${facts.pin}: ${Object.entries(facts.splits).map(([s, f]) => `${s} ${f?.length}`).join(", ")}; dataset ${facts.dataset_hash}`);
  } else if (command === "compare") {
    const record = compareFacts(read(need(values.old, "old")) as PinFacts, read(need(values.new, "new")) as PinFacts, {
      declareDifferences: values["declare-differences"] === true,
      ...(values["dataset-hash"] === undefined ? {} : { datasetHash: values["dataset-hash"] }),
    });
    writeFileSync(need(values.out, "out"), `${JSON.stringify(record, null, 2)}\n`);
    for (const s of record.verification.splits) console.log(`${s.split}: ${s.teams} teams, differing ${s.differing}`);
    console.log(`digest ${record.verification.digest}`);
  } else if (command === "approve-for-test") {
    const record = read(need(values.record, "record")) as DatasetRebind;
    const dir = need(values["out-dir"], "out-dir");
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, rebindFileName(record)), `${JSON.stringify({ ...record, approval: { journal: 1, record_sha256: rebindSha256(record) } }, null, 2)}\n`);
    console.log("the record is approved for the end-to-end read only (a test seam, not the owner's approval)");
  } else if (command === "check") {
    const a = read(need(values.record, "record")) as Record<string, unknown>;
    const b = read(need(values.committed, "committed")) as Record<string, unknown>;
    if (strip(a) !== strip(b)) throw new Error("the committed record is not the verified one");
    console.log("the committed record matches the verification");
  } else {
    throw new Error("usage: facts | compare | approve-for-test | check");
  }
} catch (error) {
  console.error(`verify-dataset-rebind: ${(error as Error).message}`);
  process.exitCode = 1;
}
