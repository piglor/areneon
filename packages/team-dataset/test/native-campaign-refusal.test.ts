// The teams the native engine refuses: read from its typed refusal, left out of a campaign's pool, counted with their entities.
import type { BattleBackend } from "@areneon/differential/battle";
import type { GenerationTeamPool } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { filterRefused, type NativeRefusal, parseRefusal, RefusalError, refusalsOf } from "../src/native-campaign-refusal.ts";

const ITEM = "the server refused the call (unsupported item mirrorherb (Garchomp): the engine does not simulate mirrorherb)";
const ABILITY = "the server refused the call (unsupported ability illusion (Zoroark): the engine does not simulate illusion)";
const hash = (n: number): string => n.toString(16).padStart(64, "0");

/** A pool of `n` one-set teams; the set's item says what a fake engine does with it. */
function poolOf(items: readonly string[]): GenerationTeamPool {
  const hashes = items.map((_, i) => hash(i + 1));
  return { teams: items.map((item) => [{ name: "", species: "Garchomp", item, ability: "", moves: [], nature: "", gender: "", evs: {}, ivs: {}, level: 50 }]) as never, hashes, known_synthetic: new Set(hashes) as never };
}

/** A fake native engine: starts a battle unless a team holds the item `mirrorherb` (then the refusal the engine sends). */
function engineOf(refuse: (item: string) => string | null): { backend: BattleBackend; started: string[]; released: string[][] } {
  const started: string[] = [];
  const released: string[][] = [];
  const backend = {
    id: "fake",
    backend_format: 1,
    backend_commit: "a".repeat(40),
    start: (batch) =>
      batch.map((b) => {
        const message = refuse((b.teams.p1[0] as { item: string }).item);
        if (message !== null) return { ok: false, error: new Error(message) };
        started.push(b.battle_id);
        return { ok: true, result: { handle: `h:${b.battle_id}`, output: {} as never } };
      }),
    step: () => [],
    release: (handles) => void released.push([...handles]),
  } as BattleBackend;
  return { backend, started, released };
}

describe("the refusal's shape", () => {
  it("reads an item and an ability from the engine's message, as the ledger names the entity", () => {
    expect(parseRefusal(new Error(ITEM))).toEqual({ kind: "item", id: "mirrorherb", entity: "item:mirrorherb" });
    expect(parseRefusal(new Error(ABILITY))).toEqual({ kind: "ability", id: "illusion", entity: "ability:illusion" });
  });
  it("reads another error as no refusal, and an `unsupported` message of another shape as an error (never as accepted)", () => {
    expect(parseRefusal(new Error("the ally team is refused by the validator"))).toBeUndefined();
    expect(() => parseRefusal(new Error("unsupported thing"))).toThrow(RefusalError);
  });
});

describe("an error that is no Error object", () => {
  it("is read by its text, and stops the check as a refusal error when the engine sends it instead of a verdict", () => {
    expect(parseRefusal(`the server refused the call (unsupported item mirrorherb (Garchomp): the engine does not simulate mirrorherb)`)).toMatchObject({ entity: "item:mirrorherb" });
    expect(parseRefusal("a plain string")).toBeUndefined();
    const pool = poolOf(["Leftovers"]);
    const backend = { start: () => [{ ok: false, error: "the server went away" }], release: () => undefined } as unknown as BattleBackend;
    expect(() => refusalsOf(backend, pool.teams)).toThrow(RefusalError);
  });
  it("orders the entities of a summary by name", () => {
    const refusals: NativeRefusal[] = [{ kind: "item", id: "b", entity: "item:b" }, { kind: "item", id: "a", entity: "item:a" }, { kind: "item", id: "c", entity: "item:c" }];
    for (const order of [[0, 1, 2], [2, 1, 0], [1, 2, 0]]) {
      const out = filterRefused(poolOf(["x", "b", "a", "c"]), [null, ...order.map((i) => refusals[i] as NativeRefusal)]);
      expect(out.refused?.entities.map((e) => e.entity)).toEqual(["item:a", "item:b", "item:c"]);
    }
  });
});

describe("asking the engine about each team", () => {
  it("answers one verdict per team in order, drops the battles it started, and batches", () => {
    const { backend, started, released } = engineOf((item) => (item === "mirrorherb" ? ITEM : null));
    const verdicts = refusalsOf(backend, poolOf(["a", "mirrorherb", "b", "mirrorherb", "c"]).teams, 2);
    expect(verdicts.map((v) => v?.entity ?? null)).toEqual([null, "item:mirrorherb", null, "item:mirrorherb", null]);
    expect(started).toHaveLength(3);
    expect(released.flat().sort()).toEqual(started.map((id) => `h:${id}`).sort());
    expect(released).toHaveLength(3);
  });
  it("stops on an error that is no refusal of a team", () => {
    const { backend } = engineOf(() => "the server refused the call (bad seed)");
    expect(() => refusalsOf(backend, poolOf(["a"]).teams)).toThrow("bad seed");
  });
  it("refuses an answer with another number of outcomes than teams", () => {
    const { backend } = engineOf(() => null);
    expect(() => refusalsOf({ ...backend, start: () => [] }, poolOf(["a"]).teams)).toThrow(RefusalError);
  });
});

describe("the pool without the refused teams", () => {
  const refusal: NativeRefusal = { kind: "item", id: "mirrorherb", entity: "item:mirrorherb" };
  const other: NativeRefusal = { kind: "ability", id: "illusion", entity: "ability:illusion" };
  it("keeps the order and the hashes of the teams it keeps, and counts what it left out per entity", () => {
    const pool = poolOf(["a", "x", "b", "y", "z"]);
    const { pool: kept, refused } = filterRefused(pool, [null, refusal, null, other, refusal]);
    expect(kept.hashes).toEqual([hash(1), hash(3)]);
    expect(kept.teams).toEqual([pool.teams[0], pool.teams[2]]);
    expect([...kept.known_synthetic].sort()).toEqual([hash(1), hash(3)]);
    expect(refused).toEqual({ teams: 3, entities: [{ entity: "ability:illusion", teams: 1 }, { entity: "item:mirrorherb", teams: 2 }] });
  });
  it("is the same pool, and no summary, when the engine refuses nothing", () => {
    const pool = poolOf(["a", "b"]);
    const result = filterRefused(pool, [null, null]);
    expect(result.pool).toBe(pool);
    expect(result.refused).toBeUndefined();
  });
  it("refuses an empty result, a wrong number of verdicts and a private component", () => {
    const pool = poolOf(["a", "b"]);
    expect(() => filterRefused(pool, [refusal, refusal])).toThrow("every team");
    expect(() => filterRefused(pool, [null])).toThrow("one refusal verdict per team");
    expect(() => filterRefused({ ...pool, private: { count: 1 } as never }, [null, null])).toThrow("private");
  });
});
