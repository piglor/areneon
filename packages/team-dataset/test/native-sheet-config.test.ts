// The inference service's --sheet-config for a run whose encoder reads opponent_sheet: the live files with their hashes, and the runs it refuses.
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { execFileSync, spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, activeFormatSample, goldenTeamVocabulary, nativeLedgerPath, readTrainingRunConfig, resolveFormat } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { REPO_ROOT } from "../src/fixtures.ts";
import { nativeSheetConfig, NativeSheetConfigError } from "../src/native-sheet-config.ts";
import { engine } from "./support.ts";

const context = { engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest };
const { features_hash } = createBeliefFeatures(context);
const header = (JSON.parse(readFileSync(join(REPO_ROOT, nativeLedgerPath(ACTIVE_FORMAT, "battle-form")), "utf8").split("\n", 1)[0] as string) as { header: { admission_hash: string; tier: string } }).header;
const sample = (name: string) => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/valid/${name}.json`), "utf8")) as { generation: { backends: Record<string, unknown>[] }; model: { encoder: Record<string, unknown> } };

function raw(hash: string | null, admission_hash = header.admission_hash) {
  const tiny = activeFormatSample(sample("tiny"));
  const backends = sample("native-backend-full").generation.backends.map((backend) => ({ ...backend, admission_hash }));
  const options = hash === null ? {} : { options: { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: hash } } };
  return { ...tiny, generation: { ...tiny.generation, backends }, model: { ...tiny.model, encoder: { ...tiny.model.encoder, ...options } } };
}
const made = (...args: Parameters<typeof raw>) => nativeSheetConfig(engine, readTrainingRunConfig(raw(...args)));
const dir = mkdtempSync(join(tmpdir(), "areneon-sheet-config-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("nativeSheetConfig", () => {
  it("names the block's own belief config, the live ledger and the SHA-256 of every file a worker reads, the shown-species table included", () => {
    const found = made(features_hash);
    expect(found.features_hash).toBe(features_hash);
    expect(found.belief_config).toBe(`config/opponent-model/${ACTIVE_FORMAT}/belief.v2.json`);
    expect(found.routing_ledger).toBe(nativeLedgerPath(ACTIVE_FORMAT, "battle-form"));
    const { prior, vocabulary, belief_config, routing_ledger } = found;
    const files = { prior, vocabulary, belief_config, routing_ledger, shown_species: vocabulary.replace("team-vocabulary.json", "shown-species.json") };
    expect(Object.keys(found.sha256).sort()).toEqual(Object.keys(files).sort());
    for (const [name, path] of Object.entries(files)) expect(found.sha256[name as keyof typeof files], name).toBe(createHash("sha256").update(readFileSync(join(REPO_ROOT, path))).digest("hex"));
  });

  it("refuses a run that reads no sheet, another belief (the uninformative one too) and another ledger's backend", () => {
    expect(() => made(null)).toThrow(NativeSheetConfigError);
    expect(() => made("5".repeat(64))).toThrow("another opponent sheet source");
    expect(() => made(createBeliefFeatures({ ...context, evidence: "none" }).features_hash)).toThrow("another opponent sheet source");
    expect(() => made(features_hash, "6".repeat(64))).toThrow("the live routing ledger");
  });

  it("is what the script writes; a refusal is its one line and exit 1", () => {
    const script = fileURLToPath(new URL("../scripts/native-sheet-config.ts", import.meta.url));
    const [config, out] = [join(dir, "run.json"), join(dir, "sheet.json")];
    writeFileSync(config, JSON.stringify(raw(features_hash)));
    execFileSync(process.execPath, [script, "--config", config, "--out", out]);
    expect(JSON.parse(readFileSync(out, "utf8"))).toEqual(made(features_hash));
    writeFileSync(config, JSON.stringify(raw(null)));
    for (const [args, message] of [[["--config", config, "--out", out], "does not read opponent_sheet"], [[], "--config and --out are required"]] as const) {
      const refused = spawnSync(process.execPath, [script, ...args], { encoding: "utf8" });
      expect(refused.status).toBe(1);
      expect(refused.stderr).toContain(message);
    }
  }, 120_000);
});
