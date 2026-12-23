// A damage row that differs from the pinned probe's, the whole way: the real training loop's driver plays two generations natively, the
// attempt machine in Node halts the third, and the driver logs it, trains on, and refuses every pair that learned from the marked games.
// The play is a stand-in (`rows_difference_driver.py`); the standing, its events, the log and the adoption gate are real. It needs Python
// with the learner's packages, and no engine.
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash } from "@areneon/differential";
import { resumeStanding, routeGame } from "@areneon/native-engine-bridge";
import { describe, expect, it } from "vitest";
import { ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const python = process.env.ARENEON_PYTHON ?? join(ROOT, ".venv", "bin", "python");
const env = { ...process.env, PYTHONPATH: [ROOT, join(ROOT, "ml"), join(ROOT, "packages/schema/python")].join(":") };
const ready = existsSync(python) && spawnSync(python, ["-c", "import torch, areneon_ml"], { env }).status === 0;

// In CI a missing Python is a failure, never a skip.
describe.skipIf(!ready && process.env.CI === undefined)("a damage row that differs, from Node through the driver to the adoption gate", () => {
  it("marks both earlier native generations, plays on Showdown from there, and no pair after them is adoptable", { timeout: 180_000 }, () => {
    const ledger = ledgerOf([{ count: 60, entities: ["move:one", "move:two"] }]);
    const directory = mkdtempSync(join(tmpdir(), "rows-difference-"));
    try {
      const run = spawnSync(python, [join(ROOT, "packages/team-dataset/test/rows_difference_driver.py")], {
        input: JSON.stringify({ directory, node: process.execPath, ledger, admission_hash: admissionHash(ledger), entities: [["move:one"], ["move:two"], [], []] }),
        encoding: "utf8",
        maxBuffer: 1 << 28,
        env,
      });
      expect(run.status, run.stderr).toBe(0);
      const found = JSON.parse(run.stdout) as { exported: boolean[]; events: { kind: string; cause: string; generation: number; generations?: number[]; backend_mode?: string }[]; native_games: number[]; reasons: string[][]; last_state: object };

      expect(found.native_games).toEqual([2, 2, 0, 0]);
      expect(found.events.map((e) => [e.kind, e.generation, e.generations ?? e.backend_mode])).toEqual([["taint", 3, [1, 2]], ["mode", 3, "showdown"]]);
      // The untrained pair, the two marked ones, and the two that learned from them.
      expect(found.reasons.map((reasons) => reasons.some((why) => why.includes("uncleared taint")))).toEqual([false, true, true, true, true]);
      expect(found.exported).toEqual([false, true]);
      expect(run.stderr).toContain("Its provenance export is marked as no evidence");

      // What the play script resumes from in the generation after it.
      const standing = resumeStanding(found.last_state as never);
      expect([standing.mode, standing.tainted]).toEqual(["showdown", [1, 2]]);
      expect(routeGame(standing, ["move:one"])).toEqual({ route: "showdown", reason: "mode" });
    } finally {
      rmSync(directory, { recursive: true, force: true });
    }
  });
});
