import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { assumedRecords, historyRecords, publicRecords, record, refusal, rowRecords, serve, type Setup, worldRecords } from "../scripts/native-observation-ref.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";

// The TypeScript reference driver of the native observation harness (ADR-033 section 8): its streams follow the
// record contract of crates/areneon-observe/src/harness.rs, and a refusal ends a stream as a reader stops.

const battle = JSON.parse(readFileSync(new URL(`../../../fixtures/showdown/${ACTIVE_FORMAT}/illusion/battle.json`, import.meta.url), "utf8")) as { channels: { p1: { lines: string[] } }; teams: { p1: unknown[] } };
const plain = JSON.parse(readFileSync(new URL(`../../../fixtures/showdown/${ACTIVE_FORMAT}/random/b00.json`, import.meta.url), "utf8")) as { channels: { p1: { lines: string[] } } };
const lines = battle.channels.p1.lines;
const plainLines = plain.channels.p1.lines;
const requests = lines.flatMap((line, index) => (line.startsWith("|request|") ? [index] : []));

describe("native-observation-ref", () => {
  it("answers the public view after each request line and at the end", () => {
    const records = [...publicRecords("p1", lines)];
    expect(records.map((r) => r.index)).toEqual([...requests, lines.length]);
    expect(records.every((r) => "value" in r)).toBe(true);
  });

  it("answers the facts before each request line", () => {
    const plainRequests = plainLines.flatMap((line, index) => (line.startsWith("|request|") ? [index] : []));
    for (const records of [[...worldRecords("p1", plainLines)], [...historyRecords("p1", plainLines)]]) {
      expect(records.map((r) => r.index)).toEqual(plainRequests);
      expect(records.every((r) => "value" in r)).toBe(true);
    }
  });

  it("stops at the first refusal of a reader, as a reader does (the Illusion replace)", () => {
    const records = [...worldRecords("p1", lines)];
    const last = records[records.length - 1] as { refusal?: { message: string } };
    expect(last.refusal?.message).toContain("illusion_replace");
    expect(records.filter((r) => "refusal" in r)).toHaveLength(1);
  });

  it("refuses a channel with a secret marker at its line, as a typed record, and stops", () => {
    const bad = [...lines.slice(0, 5), "|split|p1", ...lines.slice(5)];
    for (const records of [[...worldRecords("p1", bad)], [...historyRecords("p1", bad)]]) {
      expect(records).toHaveLength(1);
      const first = records[0] as { index: number; refusal: { class: string; message: string; line: number | null } };
      expect(first.refusal.line).toBe(5);
      expect(first.index).toBe(5);
      expect(first.refusal.message).toContain("secret_marker");
    }
    for (const records of [[...worldRecords("p3", lines)], [...historyRecords("p3", lines)]]) {
      expect(records).toHaveLength(1);
      expect((records[0] as { refusal: { message: string } }).refusal.message).toContain("bad_player");
    }
  });

  it("asks the assumed-set port once per opposing active at each request", () => {
    const asked: string[] = [];
    const setup: Setup = {
      assume: (mon) => {
        asked.push(mon.base_species);
        return { ok: true };
      },
      rows: () => null,
    };
    const records = [...assumedRecords("p1", lines, setup)];
    expect(records.map((r) => r.index)).toEqual(requests);
    expect(asked.length).toBeGreaterThan(0);
  });

  it("makes a row record for each request that has rows, and stops at a refusal", () => {
    const seen: number[] = [];
    const rows: Setup["rows"] = (_seat, upTo) => {
      seen.push(upTo.length);
      if (seen.length === 3) throw new Error("nope");
      return seen.length === 1 ? null : { rows: [] };
    };
    const records = [...rowRecords("p1", lines, battle.teams.p1, { assume: () => null, rows })];
    expect(records).toHaveLength(2);
    expect(records[0]).toEqual(record(requests[1] as number, { rows: [] }));
    expect(records[1]).toEqual(refusal(requests[2] as number, new Error("nope"), null));
  });

  it("builds refusal records from any thrown value", () => {
    expect(refusal(1, "text", 4)).toEqual({ index: 1, refusal: { class: "Error", message: "text", line: 4 } });
    const error = new RangeError("bad");
    expect(refusal(2, error, null)).toEqual({ index: 2, refusal: { class: "RangeError", message: "bad", line: null } });
  });

  it("serves every job line in one process, one framed answer per job, and goes on after a job it cannot answer", async () => {
    const root = fileURLToPath(new URL("../../..", import.meta.url));
    const job = (view: string) => JSON.stringify({ view, root, corpus: "illusion", file: `fixtures/showdown/${ACTIVE_FORMAT}/illusion/battle.json`, seat: "p1" });
    async function* input(): AsyncGenerator<string> {
      yield job("public");
      yield "  ";
      yield job("encoder");
      yield "not json";
      yield job("public");
    }
    const out: string[] = [];
    await serve(input(), (text) => out.push(text));
    expect(out).toHaveLength(4);
    const expected = [...publicRecords("p1", lines)].map((r) => `${JSON.stringify(r)}\n`).join("");
    expect(out[0]).toBe(`${expected}{"done":true}\n`);
    expect(JSON.parse(out[1] as string)).toEqual({ error: "the TypeScript reference does not answer encoder" });
    expect(typeof (JSON.parse(out[2] as string) as { error: unknown }).error).toBe("string");
    expect(out[3]).toBe(out[0]);
  });
});
