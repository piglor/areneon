// The training loop's question after a difference in the check with the run's own model, end to end: the standing file the driver
// writes, the command, and a run that resumes from its answer.
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { admissionHash, nativeCheckResultText, readNativeCheckResult } from "@areneon/differential";
import { resumeStanding } from "@areneon/native-engine-bridge";
import { describe, expect, it } from "vitest";
import { ledgerOf } from "../../native-engine-bridge/test/shadow-support.ts";
import { applyLedgerDelta } from "../src/native-ledger-delta.ts";
import { ownModelCheckCommand, type Revocation } from "../src/own-model-check.ts";

const result = readNativeCheckResult(JSON.parse(readFileSync(new URL("../../../fixtures/contracts/v1/native-check-result/valid/differences.json", import.meta.url), "utf8")));
const ids = result.differing_entities.map((e) => e.id);
const root = ledgerOf([{ count: 60, entities: [...ids, "move:other"] }]);
const state = {
  ledger: root,
  routing: { routing_format: 1, tier: root.tier, experiment_arm: false },
  events: [] as Revocation["events"],
  committed: [
    { generation: 1, entities: [ids[0] as string] },
    { generation: 2, entities: ["move:other"] },
    { generation: 3, entities: [...ids].sort() },
  ],
  ledger_delta: null as Revocation["ledger_delta"],
  journaled: [],
  last_committed: 3,
};

/** Ask as the driver does: two files and the clock. */
function ask(asked: typeof state, at = 1_800_000_000): Revocation {
  const dir = mkdtempSync(join(tmpdir(), "own-model-check-"));
  writeFileSync(join(dir, "state.json"), JSON.stringify(asked));
  writeFileSync(join(dir, "result.json"), nativeCheckResultText(result));
  return JSON.parse(ownModelCheckCommand(["--state", join(dir, "state.json"), "--result", join(dir, "result.json"), "--at", String(at)])) as Revocation;
}

describe("what a difference in the check with the run's own model revokes", () => {
  it("answers like an aborted generation, and the run resumes from the answer on Showdown", () => {
    const answer = ask(state);
    expect(answer.aborted).toBe(true);
    expect(answer.events.map((e) => [e.kind, e.generation, e.attempt, e.generations])).toEqual([
      ["ledger", 4, 1, undefined],
      ["taint", 4, 1, [1, 3]],
      ["mode", 4, 1, undefined],
    ]);
    const ledger = applyLedgerDelta(root, answer.ledger_delta as NonNullable<Revocation["ledger_delta"]>);
    expect(admissionHash(ledger)).toBe(answer.events[0]?.admission_hash);
    const resumed = resumeStanding({ ...state, ledger, events: answer.events } as never);
    expect([resumed.mode, resumed.tainted]).toEqual(["showdown", [1, 3]]);
  });

  it("goes on from a log and a ledger that were revised before, whatever the clock says", () => {
    const first = ask(state);
    const other = { ...result, corpus: { ...result.corpus, max_turns: 99 } };
    const dir = mkdtempSync(join(tmpdir(), "own-model-check-"));
    writeFileSync(join(dir, "state.json"), JSON.stringify({ ...state, events: first.events, ledger_delta: first.ledger_delta }));
    writeFileSync(join(dir, "result.json"), nativeCheckResultText(other));
    const next = JSON.parse(ownModelCheckCommand(["--state", join(dir, "state.json"), "--result", join(dir, "result.json"), "--at", "5"])) as Revocation;
    // The generations are tainted and play is stopped already: only the ledger is new.
    expect(next.events.map((e) => [e.kind, e.seq, e.at])).toEqual([["ledger", 3, 1_800_000_000]]);
    expect(next.ledger_delta?.corpora).toHaveLength(2);
  });

  it("needs its two files and a time", () => {
    for (const argv of [[], ["--state", "a", "--result", "b"], ["--state", "a", "--result", "b", "--at", "soon"]]) expect(() => ownModelCheckCommand(argv)).toThrow("are required");
  });
});
