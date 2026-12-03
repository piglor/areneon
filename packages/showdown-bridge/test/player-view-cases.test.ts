import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { buildPlayerViewCases, PLAYER_VIEW_CASES_FILE, type PlayerViewCase } from "../src/player-view-cases.ts";
import { loadRandomCorpus } from "../src/random-corpus.ts";
import { checkChannel, playerChannel } from "../src/player-channel.ts";

const committed = JSON.parse(readFileSync(PLAYER_VIEW_CASES_FILE, "utf8")) as { data_class: string; cases: PlayerViewCase[] };
const byId = new Map(committed.cases.map((c) => [c.id, c]));
const rule = (id: string): string | undefined => (byId.get(id)?.expected as { rule?: string }).rule;

describe("the PlayerView reference cases (ADR-033 step A1, the TS side of the gate)", () => {
  it("are what a fresh build gives, byte for byte", async () => {
    expect(committed.data_class).toBe("synthetic");
    expect(committed.cases).toEqual(JSON.parse(JSON.stringify(await buildPlayerViewCases())));
  }, 120_000);

  it("name the rule of every kind of refusal and accept the allowed lines", () => {
    expect(rule("envelope-extra-key")).toBe("V1");
    expect(rule("envelope-wrong-version")).toBe("V1");
    expect(rule("envelope-not-an-object")).toBe("V1");
    expect(rule("showteam-in-closed-format")).toBe("V2");
    expect(rule("open-missing-one-sheet")).toBe("V2");
    expect(rule("split-marker")).toBe("V3");
    expect(rule("opponent-exact-hp")).toBe("V3");
    expect(rule("opponent-exact-hp-b-slot")).toBe("V3");
    expect(rule("other-seats-request")).toBe("V4");
    expect(rule("request-not-json")).toBe("V4");
    expect(rule("request-extra-key")).toBe("V4");
    expect(rule("two-rules-v3-then-v4")).toBe("V3");
    expect(rule("envelope-version-one-minus-epsilon")).toBe("V1");
    expect(rule("request-integer-field-1e-17")).toBe("V4");
    expect(rule("request-two-phases")).toBe("V4");
    expect(rule("opponent-hp-then-unicode-space")).toBe("V3");
    expect(rule("opponent-hp-1000")).toBe("V3");
    expect(rule("p2-sees-p1-b-slot-exact-hp")).toBe("V3");
    expect(rule("non-ascii-opponent-exact-hp")).toBe("V3");
    expect(rule("two-rules-v2-and-v3")).toBe("V2");
    expect(rule("chat-line-with-an-opponent-name-and-a-fraction-is-refused")).toBe("V3");
    for (const id of ["request-with-rqid", "request-wait", "request-force-switch", "request-move", "opponent-hp-then-next-line-space", "opponent-hp-100-with-suffix", "opponent-hp-100-then-space", "own-b-slot-exact-hp-allowed", "non-ascii-nickname", "opponent-hp-out-of-100-allowed", "opponent-hp-of-exactly-100-is-not-seen", "own-exact-hp-allowed", "short-prefix", "p2-short-prefix", "open-regime-real-prefix"]) {
      expect(byId.get(id)?.expected.outcome, id).toBe("ok");
    }
  });

  it("carry the line index of V3 and V4 and the words of V2 and V3 only", () => {
    for (const c of committed.cases) {
      const e = c.expected as { outcome: string; rule?: string; line?: number | null; message?: string };
      if (e.outcome === "ok") continue;
      expect(e.line === null, c.id).toBe(e.rule === "V1" || e.rule === "V2");
      expect(e.message !== undefined, c.id).toBe(e.rule === "V2" || e.rule === "V3");
    }
  });

  it("refuse every omniscient log (V3 or V2, never accepted)", () => {
    const omniscient = committed.cases.filter((c) => c.id.startsWith("omniscient-"));
    expect(omniscient).toHaveLength(loadRandomCorpus().length * 2);
    for (const c of omniscient) expect(c.expected.outcome, c.id).toBe("refused");
  });

  it("accept every committed channel of the random corpus (the reference the Rust validator must equal)", () => {
    for (const battle of loadRandomCorpus()) {
      for (const player of ["p1", "p2"] as const) expect(checkChannel(battle.channels[player], "closed"), `${battle.id} ${player}`).toBeNull();
    }
  });

  it("is what playerChannel throws: the same error object", () => {
    const refusal = checkChannel(byId.get("split-marker")?.log, "closed");
    expect(refusal?.rule).toBe("V3");
    expect(() => playerChannel(byId.get("split-marker")?.log)).toThrow(refusal?.error.message ?? "");
  });
});
