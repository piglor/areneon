// The feature-set rebind verifier (Redmine #1636). Steps:
//   facts   --format FORMAT_ID --run-config RUN-CONFIG.json --showdown SHOWDOWN_DIR --commit SHA --out FACTS.json [--corpus-root ROOT] [--limit N]
//             what this checkout says under the Showdown at SHA: the identity of the set the run config names and the rows of every
//             decision of the corpora of ROOT (default: this checkout), as digests. Run it once in a checkout of the old pin and
//             once in the new one, over the SAME corpus root.
//   compare --format FORMAT_ID --old OLD.json --new NEW.json --out RECORD.json
//             prove the two identities differ only in fields a pin may change, declare every decision whose rows differ, run the
//             negative control, and write the record body (no approval)
//   check   --record RECORD.json --committed config/identity/feature-set-rebind-*.json
//             the committed record equals the verified one in everything but its approval
//   approve-for-test --record RECORD.json --out-dir DIR
//             write the record, approved with a placeholder journal, into DIR: for an end-to-end read only. It is not the owner's
//             approval and a record it writes is never committed
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import * as bridge from "@areneon/showdown-bridge";
import { loadEngine } from "@areneon/showdown-bridge";
import type { Engine, FeatureConfigs, TrainingRunConfig } from "@areneon/showdown-bridge";
import { collectFacts, type PinFacts } from "../src/feature-set-rebind-facts.ts";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const read = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));
const need = <T>(value: T | undefined, name: string): T => {
  if (value === undefined) throw new Error(`--${name} is required`);
  return value;
};

// The old pin's checkout has no unchecked read, but it computes the hash the run names, so its checked read is the set.
function setupReader(): (engine: Engine, config: TrainingRunConfig) => { configs: FeatureConfigs } | undefined {
  const b = bridge as unknown as { computedFeatureSetup?: (e: Engine, c: unknown) => { configs: FeatureConfigs } | undefined; featureSetup(e: Engine, c: unknown): { configs: FeatureConfigs } };
  return b.computedFeatureSetup !== undefined ? (e, c) => b.computedFeatureSetup?.(e, c) : (e, c) => b.featureSetup(e, c);
}

try {
  const [command, ...rest] = process.argv.slice(2);
  const { values } = parseArgs({
    args: rest,
    strict: true,
    options: { format: { type: "string" }, "run-config": { type: "string" }, showdown: { type: "string" }, commit: { type: "string" }, out: { type: "string" }, "corpus-root": { type: "string" }, limit: { type: "string" }, old: { type: "string" }, new: { type: "string" }, record: { type: "string" }, committed: { type: "string" }, "out-dir": { type: "string" } },
  });
  if (command === "facts") {
    const engine = values.showdown === undefined ? loadEngine() : loadEngine(resolve(values.showdown), need(values.commit, "commit"));
    const facts = collectFacts(engine, read(need(values["run-config"], "run-config")), need(values.format, "format"), resolve(values["corpus-root"] ?? ROOT), values.limit === undefined ? undefined : Number(values.limit), setupReader());
    writeFileSync(need(values.out, "out"), `${JSON.stringify(facts)}\n`);
    console.log(`facts under ${facts.showdown_commit}: ${facts.feature_set} named ${facts.named_hash.slice(0, 12)} computed ${facts.computed_hash.slice(0, 12)}, ${facts.decisions.length} decisions`);
  } else {
    // The comparison needs the new checkout's reader (the old pin's has none): loaded only here.
    const verify = await import("../src/feature-set-rebind-verify.ts");
    if (command === "compare") {
      const record = verify.compareFacts(read(need(values.old, "old")) as PinFacts, read(need(values.new, "new")) as PinFacts, need(values.format, "format"));
      writeFileSync(need(values.out, "out"), `${JSON.stringify(record, null, 2)}\n`);
      console.log(`${record.verification.decisions} decisions, differing ${record.verification.differing} (${record.verification.differing_share_ppm} ppm); identity differs in ${record.identity.differing_fields.join(", ")}`);
    } else if (command === "check") {
      verify.checkCommitted(read(need(values.record, "record")), read(need(values.committed, "committed")));
      console.log("the committed record is the verified one, in everything but its approval");
    } else if (command === "approve-for-test") {
      const record = verify.approveForTest(read(need(values.record, "record")));
      const dir = resolve(need(values["out-dir"], "out-dir"));
      mkdirSync(dir, { recursive: true });
      writeFileSync(join(dir, verify.recordFileName(record)), `${JSON.stringify(record, null, 2)}\n`);
      console.log(`wrote a test-approved record to ${dir}`);
    } else {
      throw new Error("usage: verify-feature-set-rebind.ts facts | compare | check | approve-for-test");
    }
  }
} catch (error) {
  console.error(`verify-feature-set-rebind: ${(error as Error).message}`);
  process.exit(1);
}
