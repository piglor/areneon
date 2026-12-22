// A difference in the check with the run's own model, the whole way (ADR-031 erratum E31.2, Check 2): the real training loop's driver
// records it, starts again, asks the real script over Node what it revokes, and goes on. The play is a stand-in
// (`own_model_check_driver.py`); the ledger, the event log, the taints and the standing the next generation resumes from are real. It
// needs Python with the learner's packages, and no engine.
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, type BackendAdmission, readBackendAdmission } from "@areneon/differential";
import { resumeStanding, routeGame } from "@areneon/native-engine-bridge";
import { describe, expect, it } from "vitest";
import { ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { applyLedgerDelta } from "../src/native-ledger-delta.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const python = process.env.ARENEON_PYTHON ?? join(ROOT, ".venv", "bin", "python");
const ready = existsSync(python) && spawnSync(python, ["-c", "import torch, areneon_ml"], { env: { ...process.env, PYTHONPATH: [join(ROOT, "ml"), join(ROOT, "packages/schema/python")].join(":") } }).status === 0;

// In CI a missing Python is a failure, never a skip: this path runs for the first time when the engine has turned out to be wrong.
describe.skipIf(!ready && process.env.CI === undefined)("a difference in the check with the run's own model, from the driver through Node", () => {
  it("revokes the entities, taints both generations that played them, and nothing is played natively again", { timeout: 180_000 }, () => {
    const result = JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/native-check-result/valid/differences.json"), "utf8")) as { differing_entities: { id: string; battles: number }[] };
    const [first, second] = result.differing_entities.map((e) => e.id) as [string, string];
    const ledger = ledgerOf([{ count: 60, entities: [first, second, "move:other"] }]);
    const directory = mkdtempSync(join(tmpdir(), "own-model-check-"));
    try {
      const run = spawnSync(python, [join(ROOT, "packages/team-dataset/test/own_model_check_driver.py")], {
        input: JSON.stringify({ directory, node: process.execPath, ledger, admission_hash: admissionHash(ledger), entities: [[first], ["move:other", second].sort(), [first], [first]], result }),
        encoding: "utf8",
        maxBuffer: 1 << 28,
        env: { ...process.env, PYTHONPATH: [ROOT, join(ROOT, "ml"), join(ROOT, "packages/schema/python")].join(":") },
      });
      expect(run.status, run.stderr).toBe(0);
      const found = JSON.parse(run.stdout) as { events: { kind: string; cause: string; admission_hash?: string; generations?: number[] }[]; delta: { delta: never }; native_games: number[]; states: { ledger: BackendAdmission; ledger_delta: never }[] };

      expect(found.native_games).toEqual([2, 2, 0, 0]);
      expect(found.events.map((e) => [e.kind, e.cause])).toEqual([["check", "declared"], ["check", "recorded"], ["mode", "check_difference"], ["ledger", "check_difference"], ["taint", "check_difference"]]);
      expect(found.events[4]?.generations).toEqual([1, 2]);

      const revised = applyLedgerDelta(ledger, found.delta.delta);
      expect(admissionHash(revised)).toBe(found.events[3]?.admission_hash);
      readBackendAdmission(structuredClone(revised), { showdown_commit: ledger.showdown_commit });
      expect(revised.revoked.map((r) => r.id)).toEqual([first, second].sort());
      expect(revised.entities.map((e) => [e.id, e.admitted])).toEqual(ledger.entities.map((e) => [e.id, e.id === "move:other"]));

      // What the play script would resume from in the two generations after it: Showdown, with the smaller ledger and the taints.
      for (const state of found.states.slice(2)) {
        const standing = resumeStanding({ ...state, ledger: applyLedgerDelta(state.ledger, state.ledger_delta) } as never);
        expect([standing.mode, standing.tainted, admissionHash(standing.ledger)]).toEqual(["showdown", [1, 2], admissionHash(revised)]);
        expect(routeGame(standing, ["move:other"])).toEqual({ route: "showdown", reason: "mode" });
      }
    } finally {
      rmSync(directory, { recursive: true, force: true });
    }
  });
});
