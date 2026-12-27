// A natively played run whose pair may not be adopted goes to the archive and comes back: the pull rebuilds it, the loop's own provenance export marks it as no
// evidence, and the command says so. The run is the real training loop's with a stand-in play (`own_model_check_driver.py`), the bucket is in memory, and the check
// is the real `loop provenance`. It needs Python with the learner's packages, and no engine.
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { BUCKET, ENV_TOKEN, SECRETS } from "../../object-store/test/support.ts";
import { provenanceExport, runArchiveCli } from "../src/run-archive-cli.ts";
import { newStore, put, removeDir, RUN_KEY, scratchDir, watchState } from "./run-archive-support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const python = process.env.ARENEON_PYTHON ?? join(ROOT, ".venv", "bin", "python");
const env = { ...process.env, PYTHONPATH: [ROOT, join(ROOT, "ml"), join(ROOT, "packages/schema/python")].join(":") };
const ready = existsSync(python) && spawnSync(python, ["-c", "import torch, areneon_ml"], { env }).status === 0;

let root: string;
beforeEach(() => void (root = scratchDir()));
afterEach(() => removeDir(root));

// In CI a missing Python is a failure, never a skip.
describe.skipIf(!ready && process.env.CI === undefined)("a native run whose pair may not be adopted, through the archive", () => {
  it("comes back whole, with a marked export and a warning that says why", { timeout: 300_000 }, async () => {
    const ledger = ledgerOf([{ count: 60, entities: ["move:one"] }]);
    const made = spawnSync(python, [join(ROOT, "packages/team-dataset/test/own_model_check_driver.py")], {
      input: JSON.stringify({ directory: root, node: process.execPath, ledger, admission_hash: "a".repeat(64), entities: [["move:one"], ["move:one"]] }),
      encoding: "utf8",
      env,
    });
    expect(made.status, made.stderr).toBe(0);
    const [dir, back] = [join(root, "run"), join(root, "back")];
    put(`${dir}.watch`, "watch.json", watchState());

    const store = newStore();
    const said: string[] = [];
    let warned = "";
    const cli = (argv: string[]): Promise<number> =>
      runArchiveCli([...argv, "--bucket", BUCKET], {
        env: ENV_TOKEN,
        openStore: () => store,
        deleteIsDenied: () => Promise.resolve(true),
        alive: () => false,
        syntheticTeams: () => { throw new Error("not asked"); },
        syntheticDataset: () => { throw new Error("not asked"); },
        provenance: provenanceExport({ ...env, ...ENV_TOKEN }, (text) => void (warned += text)),
        sheetConfig: () => "",
        sleep: () => Promise.reject(new Error("no wait expected")),
        out: (line) => said.push(line),
        err: (line) => said.push(line),
      });
    expect(await cli(["push", "--run-dir", dir]), said.join("\n")).toBe(0);
    expect(warned).toBe("");
    expect(await cli(["pull", "--run-key", RUN_KEY, "--out", back, "--python", python]), `${said.join("\n")}\n${warned}`).toBe(0);

    for (const path of ["backend-events.jsonl", "native/g000002.json", "generations/g000002/manifest.json"].filter((name) => existsSync(join(dir, name)))) expect(readFileSync(join(back, path), "utf8"), path).toBe(readFileSync(join(dir, path), "utf8"));
    expect(existsSync(join(back, "generations/g000002/manifest.json"))).toBe(true);
    const answer = JSON.parse(readFileSync(join(`${back}.pull`, "provenance", "adoption.json"), "utf8")) as { adoptable: boolean; not_for_adoption: boolean; reasons: string[] };
    expect(answer).toMatchObject({ adoptable: false, not_for_adoption: true });
    expect(warned).toContain("WARNING: no pair of this run may be adopted");
    for (const reason of answer.reasons) expect(warned).toContain(reason);
    expect(answer.reasons.join()).toContain("has no tensor audit");
    for (const secret of SECRETS) expect(warned).not.toContain(secret);
  });

  it("gives the export no credential, and passes on whatever it says, however long", () => {
    const said = join(root, "said-env");
    // A stand-in for Python: it prints its environment, then more than the usual limit of a captured output.
    writeFileSync(said, "#!/bin/sh\nenv >&2\nhead -c 3000000 /dev/zero | tr '\\0' x >&2\n", { mode: 0o755 });
    let warned = "";
    provenanceExport({ ...ENV_TOKEN, PATH: process.env.PATH, KEPT: "yes" }, (text) => void (warned += text))(said, root, join(root, "out"));
    expect(warned).toContain("KEPT=yes");
    expect(warned).not.toContain("AWS_");
    for (const secret of SECRETS) expect(warned).not.toContain(secret);
    expect(warned.length).toBeGreaterThan(3_000_000);
  });

  it("fails the pull when the export fails, for whatever reason", () => {
    let warned = "";
    const check = provenanceExport(env, (text) => void (warned += text));
    expect(() => check(python, join(root, "no-run"), join(root, "out"))).toThrow("the provenance export failed");
    expect(warned).not.toBe("");
    expect(() => check(join(root, "no-python"), root, join(root, "out"))).toThrow("the provenance export failed");
  });
});
