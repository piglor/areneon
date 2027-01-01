// The line of a finished game read where the game is written: what is refused, and that what the play process is told is the record's own.
import type { GamePlan } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { headOf, readRecord, recordOf } from "../src/held-record.ts";
import { WaveHostError } from "../src/native-wave-host.ts";
import { recordFor } from "./support/fake-wave-host.ts";

const entry = { game: 4, seed: "s", teams: { p1: 1, p2: 2 } } as unknown as GamePlan;
const record = { ...recordFor(entry, { attempt: 2, ledger_hash: "l" }), feature_state: { rows: 3, unpriced: { transformed: 1 } } };
const line = (value: unknown): Uint8Array => {
  const text = Buffer.from(typeof value === "string" ? value : JSON.stringify(value));
  const shared = new Uint8Array(new SharedArrayBuffer(text.length + 2));
  shared.set(text, 1);
  return shared.subarray(1, text.length + 1);
};

describe("a record's line", () => {
  it("is read from shared memory, and refused with a rule when it is no record without steps", () => {
    expect(recordOf(line({ kind: "record", record }))).toEqual(record);
    for (const [value, words] of [["{", "is not JSON"], [{ kind: "record", record: { ...record, attempt: -1 } }, "record is malformed"], [{ kind: "record", record, steps: [] }, "a record without steps"], [{ kind: "done", games: 1 }, "a record without steps"]] as const) {
      const read = (): unknown => recordOf(line(value));
      expect(read).toThrow(WaveHostError);
      expect(read).toThrow(words);
    }
  });

  it("gives the play process the record's words and, when asked, the record itself, read once", () => {
    const { feature_state, ...bare } = record;
    expect(headOf(bare)).not.toHaveProperty("feature_state");
    const head = headOf(record);
    const { plan_index, seed, attempt, ledger_hash, team_indices, winner, turns } = record;
    expect(head).toMatchObject({ plan_index, seed, attempt, ledger_hash, team_indices, winner, turns, feature_state, decided: record.decisions.length });
    const held = readRecord(line({ kind: "record", record }), head, () => undefined);
    expect(held.whole()).toEqual(record);
    expect(held.whole()).toBe(held.whole());
  });
});
