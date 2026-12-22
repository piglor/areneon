import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { jcs, type Json } from "../src/canonical-json.ts";
import { MechanicsProbeError } from "../src/mechanics-error.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import { type ParsedMechanicsQuery, readMechanicsQuery } from "../src/mechanics-query.ts";
import { failureReply, type ProbeServiceOptions, serveLine, slimReply, wholeReplyTo } from "../src/probe-service.ts";
import { engine, mechanics, snapshot } from "./damage-aware-support.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";

// ADR-032 L4b-2b-ii (#1588): the pinned probe as the line service the native seat's `LineTransport` talks to. It must say, for every
// query the TypeScript actor met on the committed games, exactly what the recorded answer says.
const FIXTURE = join(import.meta.dirname, `../../../fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/games.json`);
const options: ProbeServiceOptions = { context: { engine, config: mechanics, snapshot }, format_id: GOLDEN_FORMAT, data_class: "synthetic" };

describe("the probe service", () => {
  const committed = JSON.parse(readFileSync(FIXTURE, "utf8")) as { probe: Record<string, unknown> };

  it("answers every recorded query with the recorded answer", () => {
    const keys = Object.keys(committed.probe);
    expect(keys.length).toBeGreaterThan(1000);
    for (const key of keys) expect(serveLine(options, key)).toBe(jcs(committed.probe[key] as Json));
  }, 120_000);

  it("answers a query the probe refuses with a refusal reply, not a crash", () => {
    // the mechanics config is of the live format, so a service serving another format's queries gets the probe's own refusal for each
    const key = Object.keys(committed.probe)[0] as string;
    expect(serveLine({ ...options, format_id: "gen9championsdoublescustomgame" }, key)).toBe('{"kind":"refused","status":false}');
  });

  it("gives the probe's whole answer to the feature rows, with every reason and knock-out count", () => {
    const seen = new Set<string>();
    for (const key of Object.keys(committed.probe).slice(0, 400)) {
      const query = readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query: JSON.parse(key) as unknown });
      const reply = JSON.parse(serveLine({ ...options, replies: "whole" }, key)) as { kind: string; answer?: { kind: string; ko?: object }; reason?: string };
      seen.add(reply.kind);
      if (reply.kind === "computed" || reply.kind === "unsupported") {
        const result = probeMechanics(options.context, query).result as { answer?: unknown; reason?: string };
        expect(jcs((reply.answer ?? null) as unknown as Json)).toBe(jcs((result.answer ?? null) as Json));
        expect(reply.reason).toBe(result.reason);
        if (reply.answer?.kind === "damage") expect(reply.answer.ko).toBeTypeOf("object");
      }
    }
    expect(seen).toContain("computed");
    expect(seen).toContain("unsupported");
  }, 120_000);

  it("names a refusal for the feature rows as for the scorer", () => {
    const query = { kind: "stats", set: "x" } as unknown as ParsedMechanicsQuery["query"];
    const parsed = { schema_version: 1, data_class: "synthetic", format_id: "gen9championsdoublescustomgame", query } as unknown as ParsedMechanicsQuery;
    expect(wholeReplyTo(options.context, parsed)).toEqual({ kind: "refused", status: false });
  });

  it("names which limit a speed order met for the feature rows, and only says that it met one to the scorer", () => {
    const paste = (species: string, ability: string, move: string): string => `${species}\nAbility: ${ability}\nLevel: 50\nEVs: 1 HP\nHardy Nature\n- ${move}\n`;
    const mon = (set: string) => ({ set, boosts: { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, status: null, hp: null, mega: false });
    const side = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
    const order = (set: string, move: string): string =>
      JSON.stringify({
        kind: "speed_order",
        sides: [[mon(set)], [mon(paste("Garchomp", "Rough Skin", "Earthquake"))]],
        actions: [{ side: 0, position: 0, move, mega: false }, { side: 1, position: 0, move: "earthquake", mega: false }],
        state: { weather: null, terrain: null, trick_room: false, sides: [side, side] },
      });
    // Focus Punch queues a second action, and Stall takes a tenth off the priority.
    const limits = [["unqueueable", order(paste("Lucario", "Steadfast", "Focus Punch"), "focuspunch")], ["fractional_priority", order(paste("Sableye", "Stall", "Night Shade"), "nightshade")]] as const;
    for (const [limit, line] of limits) {
      expect(JSON.parse(serveLine({ ...options, replies: "whole" }, line)), limit).toEqual({ kind: "limit", limit });
      expect(JSON.parse(serveLine(options, line)), limit).toEqual({ kind: "limit" });
    }
  });

  it("stops at a set the engine does not take: the native side sends legal sets only", () => {
    const illegal = JSON.stringify({ kind: "stats", set: "Garchomp\nAbility: Levitate\nLevel: 50\n- Earthquake\n" });
    expect(() => serveLine({ ...options, replies: "whole" }, illegal)).toThrow("of a kind the native side does not read: refused");
  });

  it("refuses a line that is not a query", () => {
    expect(() => serveLine(options, "not json")).toThrow();
    expect(() => serveLine(options, '{"kind":"nothing"}')).toThrow(/invalid MechanicsQuery/);
  });

  it("maps a probe's refusals the way the native side reads them", () => {
    const speed = { kind: "speed_order" } as ParsedMechanicsQuery["query"];
    const damage = { kind: "damage" } as ParsedMechanicsQuery["query"];
    const refusal = (message: string) => new MechanicsProbeError(message);
    expect(failureReply(speed, refusal("the action needs more than a move and a Mega Evolution (x)"))).toEqual({ kind: "limit" });
    expect(failureReply(speed, refusal("the action's priority is not a whole number"))).toEqual({ kind: "limit" });
    // a limit is a speed order's alone
    expect(failureReply(damage, refusal("the action needs more than a move and a Mega Evolution"))).toEqual({ kind: "refused", status: false });
    expect(failureReply(speed, refusal("the engine does not take that status"))).toEqual({ kind: "refused", status: true });
    expect(failureReply(damage, refusal("something else"))).toEqual({ kind: "refused", status: false });
  });

  it("keeps only what the scorer reads and refuses a kind it does not know", () => {
    expect(slimReply({ kind: "unsupported" })).toEqual({ kind: "unsupported" });
    expect(slimReply({ kind: "computed", answer: { kind: "stats", stats: { hp: 200, atk: 1 } } })).toEqual({ kind: "computed", answer: { kind: "stats", stats: { hp: 200 } } });
    expect(() => slimReply({ kind: "computed", answer: { kind: "move_outcome" } })).toThrow(/does not read/);
  });
});
