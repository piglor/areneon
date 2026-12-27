// The level-1 entity and exercising rule, held on hand-built descriptors.
import { describe, expect, it } from "vitest";
import type { MechanicsResult } from "@areneon/schema/types/v1/mechanics-result.ts";
import { EntityError, type MechanicsDescriptor, mechanicsEntities, mechanicsExercised, mechanicsLevel, type MonFacts } from "../src/mechanics-level.ts";

const mon = (species: string, extra: Partial<MonFacts> = {}): MonFacts => ({ species, ability: `${species}ability`, item: null, moves: [], status: null, volatiles: [], ...extra });
const damage: MechanicsDescriptor = {
  kind: "damage",
  mons: [mon("garchomp", { item: "choiceband", moves: ["earthquake", "protect"], status: "brn", volatiles: ["taunt"] }), mon("rotomwash")],
  used_moves: ["earthquake"],
  weather: "raindance",
  terrain: null,
  trick_room: true,
  side_conditions: ["reflect"],
  slot_conditions: ["wish"],
  history: false,
};
const computed = (kind: string) => ({ ok: true as const, result: { kind: "computed", answer: { kind } } as unknown as MechanicsResult });
const of = (kind: string) => ({ ok: true as const, result: { kind } as unknown as MechanicsResult });

describe("mechanicsEntities", () => {
  it("names every species forme, ability, item, status, volatile, used move, field and side and slot condition, and no unused set move", () => {
    expect(mechanicsEntities(damage)).toEqual([
      "ability:garchompability",
      "ability:rotomwashability",
      "field:trickroom",
      "item:choiceband",
      "kind:damage",
      "move:earthquake",
      "side:reflect",
      "slot:wish",
      "species:garchomp",
      "species:rotomwash",
      "status:brn",
      "volatile:taunt",
      "weather:raindance",
    ]);
    expect(mechanicsEntities({ ...damage, weather: null, trick_room: false, terrain: "electricterrain", side_conditions: [], slot_conditions: [], mons: [mon("a")], used_moves: [] })).toEqual(["ability:aability", "kind:damage", "species:a", "terrain:electricterrain"]);
  });
  it("counts a damage query with the steps before the damage as a kind of its own, and nothing else of it differently", () => {
    const own = (ids: string[]) => ids.map((one) => (one === "kind:damage" ? "kind:damage_hit_steps" : one));
    const steps: MechanicsDescriptor = { ...damage, hit_steps: true };
    expect(mechanicsEntities(steps)).toEqual(own(mechanicsEntities(damage)));
    expect(mechanicsExercised(steps, computed("damage"))).toEqual(own(mechanicsExercised(damage, computed("damage"))));
    expect(mechanicsExercised(steps, of("refused"))).toEqual(["kind:damage_hit_steps"]);
  });
  it("refuses an id that is not an engine id", () => {
    expect(() => mechanicsEntities({ ...damage, used_moves: ["Earthquake"] })).toThrow(EntityError);
  });
});

describe("a query's entities are what its answer can depend on (#1614)", () => {
  const withMoves = (kind: MechanicsDescriptor["kind"]): MechanicsDescriptor => ({ ...damage, kind, mons: [mon("a", { moves: ["tackle", "protect"] }), mon("b", { moves: ["surf", "toxic"] })], used_moves: ["tackle"], weather: null, trick_room: false, side_conditions: [], slot_conditions: [] });
  it("does not count an unused move of a damage or speed order query", () => {
    for (const kind of ["damage", "speed_order"] as const) {
      const entities = mechanicsEntities(withMoves(kind));
      expect(entities).toContain("move:tackle");
      for (const unused of ["move:protect", "move:surf", "move:toxic"]) expect(entities).not.toContain(unused);
    }
  });
  it("is a superset of what the oracle's computed answer reads, so exercised never exceeds present", () => {
    for (const kind of ["damage", "speed_order", "stats", "move_outcome"] as const) {
      const d = kind === "stats" ? { ...withMoves(kind), mons: [mon("a")], used_moves: [] } : withMoves(kind);
      const entities = new Set(mechanicsEntities(d));
      for (const e of mechanicsExercised(d, computed(kind))) expect(entities.has(e)).toBe(true);
    }
  });
  it("names the kind and the species alone for stats", () => {
    expect(mechanicsEntities({ ...damage, kind: "stats", mons: [mon("garchomp", { item: "choiceband", moves: ["earthquake"], status: "brn" })], used_moves: [] })).toEqual(["kind:stats", "species:garchomp"]);
  });
  it("keeps every set move for a move outcome, which may call them", () => {
    expect(mechanicsEntities(withMoves("move_outcome"))).toEqual(expect.arrayContaining(["move:protect", "move:surf", "move:toxic", "move:tackle"]));
  });
});

describe("declared history keeps every set move (review of #562)", () => {
  const sets = (history: boolean, extra: string): MechanicsDescriptor => ({ ...damage, history, mons: [mon("a", { moves: ["lastresort", "tackle", "protect", extra] }), mon("b")], used_moves: ["lastresort"], weather: null, trick_room: false, side_conditions: [], slot_conditions: [] });
  it("gives two sets that differ only in an unused move different entities when history is declared", () => {
    expect(mechanicsEntities(sets(true, "surf"))).not.toEqual(mechanicsEntities(sets(true, "toxic")));
    expect(mechanicsEntities(sets(true, "surf"))).toEqual(expect.arrayContaining(["move:tackle", "move:protect", "move:surf"]));
    for (const kind of ["damage", "speed_order"] as const) expect(mechanicsEntities({ ...sets(true, "surf"), kind })).toContain("move:protect");
  });
  it("still narrows a history-free query", () => {
    expect(mechanicsEntities(sets(false, "surf"))).toEqual(mechanicsEntities(sets(false, "toxic")));
  });
});

describe("mechanicsExercised", () => {
  it("reads only the kind on a refusal or a refused result, and the used moves on unsupported", () => {
    expect(mechanicsExercised(damage, { ok: false, error: new Error("x") })).toEqual(["kind:damage"]);
    expect(mechanicsExercised(damage, of("refused"))).toEqual(["kind:damage"]);
    const unsupported = (reason: string) => ({ ok: true as const, result: { kind: "unsupported", reason } as unknown as MechanicsResult });
    expect(mechanicsExercised(damage, unsupported("query_kind"))).toEqual(["kind:damage", "move:earthquake"]);
    for (const reason of ["random_effect", "history_unknown", "scenario_rule_table"]) expect(mechanicsExercised(damage, unsupported(reason))).toEqual(["kind:damage"]);
  });
  it("reads a damage answer's move, both Pokemon, the field and sides, never an unused set move or a volatile", () => {
    const read = mechanicsExercised(damage, computed("damage"));
    expect(read).toEqual(["ability:garchompability", "ability:rotomwashability", "field:trickroom", "item:choiceband", "kind:damage", "move:earthquake", "side:reflect", "species:garchomp", "species:rotomwash", "status:brn", "weather:raindance"]);
    expect(read).not.toContain("move:protect");
  });
  it("reads volatiles and slot conditions for a move outcome, species alone for stats", () => {
    expect(mechanicsExercised({ ...damage, kind: "move_outcome" }, computed("move_outcome"))).toEqual(expect.arrayContaining(["volatile:taunt", "slot:wish"]));
    expect(mechanicsExercised({ ...damage, kind: "speed_order" }, computed("speed_order"))).not.toContain("volatile:taunt");
    expect(mechanicsExercised({ ...damage, kind: "stats", used_moves: [] }, computed("stats"))).toEqual(["kind:stats", "species:garchomp", "species:rotomwash"]);
  });
});

describe("mechanicsLevel", () => {
  it("describes each input once and answers by the query hash", () => {
    let calls = 0;
    const level = mechanicsLevel<{ q: string }>({
      describe: () => {
        calls += 1;
        return damage;
      },
      queryHash: (input) => input.q,
      errorKey: (error) => (error as Error).message,
    });
    const input = { q: "h1" };
    expect(level.entities(input)).toContain("kind:damage");
    expect(level.exercised(input, of("refused"))).toEqual(["kind:damage"]);
    expect(calls).toBe(1);
    expect(level.key(input)).toBe("h1");
    expect(level.answers(input, { query_hash: "h1" } as MechanicsResult)).toBe(true);
    expect(level.answers(input, { query_hash: "h2" } as MechanicsResult)).toBe(false);
    expect(level.bytes({ query_hash: "h1" } as MechanicsResult)).toEqual({ query_hash: "h1" });
    expect(level.errorKey(new Error("w"))).toBe("w");
    expect(level.name).toBe("mechanics-query");
  });
});
