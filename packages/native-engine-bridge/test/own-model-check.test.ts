// What a difference in the check with the run's own model does to a standing (ADR-031 erratum E31.2, Check 2): the ledger it leaves is
// one the reader takes, and every log it writes is one the readers accept.
import { readFileSync } from "node:fs";
import { admissionHash, type BackendAdmission, type NativeCheckResult, readBackendAdmission, readBackendEvents, readNativeCheckResult } from "@areneon/differential";
import { beforeAll, describe, expect, it } from "vitest";
import { afterOwnModelCheck, afterShadow, newStanding, routeGame, setMode, type Standing } from "../src/index.ts";
import { entitiesOf, ledgerOf, traceNamed } from "./shadow-support.ts";

const TEAM = entitiesOf(traceNamed("x"));
const HASH = "c".repeat(64);
const SAMPLE = JSON.parse(readFileSync(new URL("../../../fixtures/contracts/v1/native-check-result/valid/differences.json", import.meta.url), "utf8")) as NativeCheckResult;
let ledger: BackendAdmission;
beforeAll(() => {
  ledger = ledgerOf([{ count: 60, entities: [...TEAM, "move:other"] }]);
});

/** The sample's two differences, at which `ids` were active (the last of them in the second one only). */
const found = (...ids: string[]): NativeCheckResult => {
  const [first, second] = SAMPLE.differences.map((d) => d.index) as [number, number];
  const entries = ids.map((id, i) => (i < ids.length - 1 || ids.length === 1 ? { id, battles: 2, first_index: first } : { id, battles: 1, first_index: second }));
  return readNativeCheckResult({ ...SAMPLE, differing_entities: entries.sort((a, b) => (a.id < b.id ? -1 : 1)) });
};
const at = (generation: number, attempt = 1) => ({ generation, attempt, at: 1_800_000_000 + generation });
const played = (s: Standing, generation: number, entities: string[]): Standing => afterShadow(s, { ...at(generation), report: null, entities }).standing;

describe("a difference in the check with the run's own model", () => {
  it("revokes what was active, taints every generation that played it and ends native play", () => {
    const [one, two] = TEAM as [string, string];
    const before = played(played(played(newStanding(ledger), 1, [one]), 2, ["move:other"]), 3, [two, "move:other"]);
    const after = afterOwnModelCheck(before, at(4), found(one, two), HASH);
    expect(after.events.map((e) => [e.kind, e.cause, e.generations ?? e.backend_mode ?? e.admission_hash])).toEqual([
      ["ledger", "check_difference", admissionHash(after.ledger)],
      ["taint", "check_difference", [1, 3]],
      ["mode", "check_difference", "showdown"],
    ]);
    expect([after.mode, after.tainted]).toEqual(["showdown", [1, 3]]);
    readBackendEvents([...after.events]);
    const kept = readBackendAdmission(structuredClone(after.ledger), { showdown_commit: ledger.showdown_commit });
    expect(kept.revoked).toEqual([one, two].map((id, i) => ({ id, corpus: `own-model-check-${HASH.slice(0, 16)}`, position: i })).sort((a, b) => (a.id < b.id ? -1 : 1)));
    expect(kept.entities.find((e) => e.id === one)?.admitted).toBe(false);
    expect(kept.entities.find((e) => e.id === "move:other")?.admitted).toBe(true);
    expect(routeGame({ ...after, mode: "native" }, [one])).toEqual({ route: "showdown", reason: { entity: one } });
  });

  it("writes no second mode event when play was stopped already, and no taint when nobody played it", () => {
    const stopped = afterOwnModelCheck(newStanding(ledger), at(4), found("ability:unseen"), HASH);
    expect(stopped.events.map((e) => e.kind)).toEqual(["ledger", "mode"]);
    const events = stopped.events.slice(1).map((e) => ({ ...e, seq: 0, prev: "0".repeat(64) }));
    const again = afterOwnModelCheck({ ...newStanding(ledger, "showdown"), events }, at(5), found("ability:unseen"), HASH);
    expect(again.events.map((e) => e.kind)).toEqual(["mode", "ledger"]);
    expect(() => setMode(again, at(6), "native", "owner_decision")).toThrow("does not go back to native");
  });

  it("places an entity above the listed differences at the first position the list does not hold", () => {
    const result = structuredClone(SAMPLE) as NativeCheckResult;
    const last = Math.max(...result.differences.map((d) => d.index)) + 1;
    const cut = { ...result, differing_battles: 1_005, differing_entities: [{ id: TEAM[0] as string, battles: 1, first_index: last }] } as NativeCheckResult;
    const after = afterOwnModelCheck(newStanding(ledger), at(4), cut, HASH);
    expect(after.ledger.revoked).toEqual([{ id: TEAM[0], corpus: `own-model-check-${HASH.slice(0, 16)}`, position: result.differences.length }]);
  });

  it("is asked for only when there is a difference", () => {
    const none = { ...SAMPLE, differing_battles: 0, differing_entities: [], differences: [] } as unknown as NativeCheckResult;
    expect(() => afterOwnModelCheck(newStanding(ledger), at(4), none, HASH)).toThrow("found no difference");
  });
});
