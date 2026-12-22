// The inference service's --features-config for a run whose encoder reads candidate_features: the ledger the run names with the other files and
// their hashes, the runs it refuses, and the check that a run's service was given it.
import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_FORMAT, activeFormatSample, computedFeatureSetup, nativeLedgerPath, PINNED_NINJASK_COMMIT, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { REPO_ROOT } from "../src/fixtures.ts";
import { checkFeaturesServed, nativeFeaturesConfig, NativeFeaturesConfigError, probeLedgerPath } from "../src/native-features-config.ts";
import { engine } from "./support.ts";

const sample = (name: string) => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/valid/${name}.json`), "utf8")) as { generation: { backends: Record<string, unknown>[] }; model: { encoder: object } };
const LEDGER = (JSON.parse(readFileSync(join(REPO_ROOT, nativeLedgerPath(ACTIVE_FORMAT, "damage-report")), "utf8")) as { admission_hash: string }).admission_hash;

function raw(change: { set?: string | null; hash?: string; probe?: Record<string, unknown> | null } = {}) {
  const tiny = activeFormatSample(sample("tiny"));
  const [battle] = sample("native-backend-full").generation.backends;
  const { set = "probe-damage/1", probe = {} } = change;
  const probeEntry = probe === null ? [] : [{ kind: "probe-native", backend_format: 1, backend_commit: PINNED_NINJASK_COMMIT, admission_hash: LEDGER, ...probe }];
  const run = (feature_set_hash: string) => ({
    ...tiny,
    generation: { ...tiny.generation, backends: [battle, ...(set === null ? [] : probeEntry)] },
    model: { ...tiny.model, encoder: { ...tiny.model.encoder, ...(set === null ? {} : { options: { candidate_features: { feature_set: set, feature_set_hash } } }) } },
  });
  const found = set === null ? "" : (computedFeatureSetup(engine, readTrainingRunConfig(run("0".repeat(64))))?.found as string);
  return run(change.hash ?? found);
}
const run = (...args: Parameters<typeof raw>) => readTrainingRunConfig(raw(...args));
const dir = mkdtempSync(join(tmpdir(), "areneon-features-config-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("nativeFeaturesConfig", () => {
  it("names the run's own ledger and the SHA-256 of every file a worker reads", () => {
    const found = nativeFeaturesConfig(engine, run(), "/data", 3);
    expect(found.ledger).toBe(nativeLedgerPath(ACTIVE_FORMAT, "damage-ledger"));
    expect(found.ledger).toBe(probeLedgerPath(ACTIVE_FORMAT, LEDGER));
    for (const file of ["ledger", "form_table", "mechanics"] as const) expect(found.sha256[file], file).toBe(createHash("sha256").update(readFileSync(join(REPO_ROOT, found[file]))).digest("hex"));
    expect(found).toMatchObject({ probe_commit: PINNED_NINJASK_COMMIT, showdown_commit: engine.commit, probe_dex: `/data/format/${ACTIVE_FORMAT}.json`, pinned_processes: 3 });
    expect(found.pinned.args.at(-1)).toBe("--whole");
    for (const service of [found.pinned, found.legality]) expect(readFileSync(service.args[0] as string, "utf8")).not.toBe("");
  });

  it("refuses a run without features, of another feature set than this checkout's, or without its probe ledger", () => {
    const refused = (...args: Parameters<typeof raw>) => expect(() => nativeFeaturesConfig(engine, run(...args), "/data"));
    refused({ set: null }).toThrow("does not read candidate_features");
    refused({ hash: "5".repeat(64) }).toThrow("which this checkout computes as");
    refused({ probe: null }).toThrow("names no native probe ledger");
    refused({ probe: { admission_hash: "6".repeat(64) } }).toThrow("not a committed ledger of the live pins");
    // The live ledger of every query kind is no ledger of the damage features, though it is committed for the same pins.
    const shared = (JSON.parse(readFileSync(join(REPO_ROOT, nativeLedgerPath(ACTIVE_FORMAT, "probe-report")), "utf8")) as { admission_hash: string }).admission_hash;
    refused({ probe: { admission_hash: shared } }).toThrow("not a committed ledger of the live pins");
    refused({ probe: { admission_hash: `${LEDGER.slice(0, 12)}${"0".repeat(52)}` } }).toThrow("its admission_hash differs");
    refused({ probe: { backend_commit: "7".repeat(40) } }).toThrow("another native probe than the live one");
    for (const count of [0, 17, 1.5]) expect(() => nativeFeaturesConfig(engine, run(), "/data", count)).toThrow("from 1 to 16");
  });

  it("is what the script writes; a refusal is its one line and exit 1", () => {
    const script = fileURLToPath(new URL("../scripts/native-features-config.ts", import.meta.url));
    const [config, out] = [join(dir, "run.json"), join(dir, "features.json")];
    writeFileSync(config, JSON.stringify(raw()));
    execFileSync(process.execPath, [script, "--config", config, "--ninjask-data", "/data", "--out", out, "--pinned-processes", "2"]);
    expect(JSON.parse(readFileSync(out, "utf8"))).toEqual(nativeFeaturesConfig(engine, run(), "/data", 2));
    const refused = spawnSync(process.execPath, [script, "--config", config], { encoding: "utf8" });
    expect(refused.status).toBe(1);
    expect(refused.stderr).toContain("--config, --ninjask-data and --out are required");
  }, 120_000);
});

describe("checkFeaturesServed", () => {
  it("passes a service that was given the run's own file, and a run without features", () => {
    const file = join(dir, "served.json");
    writeFileSync(file, JSON.stringify(nativeFeaturesConfig(engine, run(), "/elsewhere", 2)));
    checkFeaturesServed(engine, run(), ["python", "--features-config", file]);
    checkFeaturesServed(engine, run(), ["python", `--features-config=${file}`]);
    checkFeaturesServed(engine, run({ set: null }), undefined);
  });

  it("refuses any other host, a service without the file, an unreadable one and one of another run or checkout", () => {
    const check = (command: string[] | undefined) => expect(() => checkFeaturesServed(engine, run(), command));
    check(undefined).toThrow(NativeFeaturesConfigError);
    check(["python"]).toThrow("needs --features-config");
    check(["python", "--features-config", join(dir, "none.json")]).toThrow("cannot be read");
    const file = join(dir, "other.json");
    const mine = nativeFeaturesConfig(engine, run(), "/data");
    for (const other of [{ ...mine, sha256: { ...mine.sha256, ledger: "0".repeat(64) } }, { ...mine, probe_commit: "1".repeat(40) }, { ...mine, showdown_commit: "1".repeat(40) }, {}]) {
      writeFileSync(file, JSON.stringify(other));
      check(["python", "--features-config", file]).toThrow("write it again");
    }
  });
});
