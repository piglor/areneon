import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type NativeGameRecord, nativeEpisodeSource, NativeRecordError } from "../src/index.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";

// A record the Rust loop wrote on its fake engine (crates/areneon-loop/tests/record_fixture.rs). Its shape is
// the NativeGameRecord of native-episode.ts: the reader must get past its shape check, and the keys must be those
// of the type, no more and no fewer.
const record = JSON.parse(readFileSync(new URL("../../../fixtures/native-loop/fake-record.json", import.meta.url), "utf8")) as NativeGameRecord;

const KEYS = [
  "attempt", "channels", "choices", "decisions", "ledger_hash", "plan_index", "request_hashes", "seed", "team_hashes", "team_indices",
  "turns", "winner",
];

describe("the Rust loop's NativeGameRecord", () => {
  it("has exactly the keys of the TypeScript type", () => expect(Object.keys(record).sort()).toEqual(KEYS));

  it("passes the reader's shape check and stops at the first check that needs the real pool", () => {
    const pool = { teams: [[], []], manifest: { showdown_commit: "x", format_id: ACTIVE_FORMAT } } as never;
    let code = "";
    try {
      nativeEpisodeSource(record, pool);
    } catch (e) {
      code = e instanceof NativeRecordError ? e.code : String(e);
    }
    // The fake engine's teams and lines are not real: the reader refuses on the team hash, not on the shape.
    expect(code).toBe("team_hash_mismatch");
  });

  it("records a refusal as the engine's text and the next request as request_seq + 1", () => {
    const refused = record.choices.filter((c) => c.refused !== undefined);
    expect(refused.length).toBeGreaterThan(0);
    for (const c of refused) {
      const next = record.choices.slice(record.choices.indexOf(c) + 1).find((n) => n.player === c.player);
      expect(next?.request_seq).toBe(c.request_seq + 1);
      expect(c.refused).toMatch(/^\[Unavailable choice\]/);
    }
  });
});
