// A resumed run rebuilds `Standing.history` from its committed generations (N7 prerequisite 4, #1538): the BackendEvent log does
// not say which generation held which native entities, and a missing history would silently miss a later taint.
import { admissionHash, type BackendAdmission } from "@areneon/differential";
import { beforeAll, describe, expect, it } from "vitest";
import { afterShadow, newStanding, restoreHistory, type Standing, StandingError } from "../src/index.ts";
import { entitiesOf, ledgerOf, reportOf, traceNamed } from "./shadow-support.ts";

const TEAM = entitiesOf(traceNamed("x"));
let ledger: BackendAdmission;
beforeAll(() => {
  ledger = ledgerOf([{ count: 60, entities: TEAM }]);
});
const at = (generation: number, attempt = 1) => ({ generation, attempt, at: 1_800_000_000 + generation * 100 + attempt });
const SORTED = [...TEAM].sort();
const committed = (generation: number, entities: string[]) => ({ generation, entities });

describe("restoreHistory", () => {
  it("gives the history of a run that played on without a restart", () => {
    const live = [2, 3].reduce<Standing>((s, g) => afterShadow(s, { ...at(g), report: null, entities: [...TEAM] }).standing, newStanding(ledger));
    const fresh = restoreHistory(newStanding(ledger), [committed(2, SORTED), committed(3, SORTED)]);
    expect(fresh.history).toEqual(live.history);
  });

  it("makes a taint found after the resume as a live run would", async () => {
    const live = afterShadow(afterShadow(newStanding(ledger), { ...at(2), report: null, entities: [...TEAM] }).standing, { ...at(3), report: await reportOf(ledger, 3, 1, "differs"), entities: [...TEAM] });
    const resumed = afterShadow(restoreHistory(newStanding(ledger), [committed(2, SORTED)]), { ...at(3), report: await reportOf(ledger, 3, 1, "differs"), entities: [...TEAM] });
    expect(resumed.standing.tainted).toEqual(live.standing.tainted);
    expect(resumed.standing.tainted).toEqual([2]);
    // Negative control: without the rebuild the taint is silently missed.
    const missed = afterShadow(newStanding(ledger), { ...at(3), report: await reportOf(ledger, 3, 1, "differs"), entities: [...TEAM] });
    expect(missed.standing.tainted).toEqual([]);
  });

  it("refuses unordered or repeated generations, empty or unsorted entities, and a generation below 1", () => {
    const s = newStanding(ledger);
    for (const bad of [[committed(3, ["a:x"]), committed(2, ["a:x"])], [committed(2, ["a:x"]), committed(2, ["a:x"])], [committed(2, [])], [committed(2, ["b:y", "a:x"])], [committed(2, ["a:x", "a:x"])], [committed(0, ["a:x"])], [committed(1.5, ["a:x"])]]) {
      expect(() => restoreHistory(s, bad)).toThrowError(StandingError);
    }
  });

  it("refuses a standing whose taints or events name a generation the history lacks, and one that already has another history", async () => {
    const live = afterShadow(afterShadow(newStanding(ledger), { ...at(2), report: null, entities: [...TEAM] }).standing, { ...at(3), report: await reportOf(ledger, 3, 1, "differs"), entities: [...TEAM] }).standing;
    expect(live.tainted).toEqual([2]);
    const bare: Standing = { ...live, history: [] };
    expect(() => restoreHistory(bare, [committed(5, SORTED)])).toThrowError(StandingError);
    expect(restoreHistory(bare, [committed(2, SORTED)]).history).toEqual([committed(2, SORTED)]);
    expect(() => restoreHistory(live, [committed(2, ["other:z"])])).toThrowError(StandingError);
    expect(restoreHistory(live, live.history.map((h) => ({ ...h }))).history).toEqual(live.history);
  });

  it("keeps the ledger, mode and events", () => {
    const s = restoreHistory(newStanding(ledger), [committed(2, ["a:x"])]);
    expect(admissionHash(s.ledger)).toBe(admissionHash(ledger));
    expect(s.mode).toBe("native");
    expect(s.events).toEqual([]);
  });
});
