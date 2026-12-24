// A change of the mechanics queries leaves the older feature sets as they were: what `probe-damage/1`, `/2`, `/3`, `probe-damage-belief/1` and
// `probe-outcome/1` ask, are answered and build in committed battles is, byte for byte, what was recorded before the change.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { FILES, SETS, type SetRecord, setRecord } from "../scripts/feature-set-bytes.ts";

const committed = JSON.parse(readFileSync(new URL(`../../../fixtures/mechanics/${ACTIVE_FORMAT}/feature-set-bytes.json`, import.meta.url), "utf8")) as { records: SetRecord[] };
const recordOf = (file: string, seat: string, set: string): SetRecord => committed.records.find((r) => r.file === file && r.seat === seat && r.feature_set === set) as SetRecord;

describe("the bytes of the feature sets that ask no hit steps", () => {
  it("records every battle, seat and set, each set with screen-ending moves into a side behind a screen", () => {
    expect(committed.records.map((r) => [r.file, r.seat, r.feature_set])).toEqual(FILES.flatMap((file) => ["p1", "p2"].flatMap((seat) => SETS.map((set) => [file, seat, set]))));
    for (const set of SETS) for (const file of FILES) expect(committed.records.some((r) => r.feature_set === set && r.file === file && r.breakers_into_screens > 0)).toBe(true);
  });

  it.each(FILES.flatMap((file) => (["p1", "p2"] as const).map((seat) => ({ file, seat }))))("are the recorded ones: $file $seat", { timeout: 300_000 }, ({ file, seat }) => {
    for (const set of SETS) expect(setRecord(file, seat, set)).toEqual(recordOf(file, seat, set));
  });

  it("are other bytes when a damage query of probe-damage/1 asks the hit steps", { timeout: 300_000 }, () => {
    const [file] = FILES as [string];
    const changed = setRecord(file, "p1", "probe-damage/1", (asked) => (asked.query.kind === "damage" ? ({ ...asked, query: { ...asked.query, hit_steps: true } } as typeof asked) : asked));
    const recorded = recordOf(file, "p1", "probe-damage/1");
    expect(changed.queries).toBe(recorded.queries);
    expect(changed.queries_sha256).not.toBe(recorded.queries_sha256);
    expect(changed.answers_sha256).not.toBe(recorded.answers_sha256);
  });
});
