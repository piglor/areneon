// Per-game routing of a generation's plan (ADR-031 section 2 with erratum E31.1, ADR-032 section 7): a pure function of the plan
// entry (its two teams and its seats' actors), the ledger in force and the mode.
import type { BackendAdmission } from "@areneon/differential";
import type { FormTable } from "@areneon/differential/battle";
import { beforeAll, describe, expect, it } from "vitest";
import { detailCounts, newStanding, NATIVE_ACTOR_PREFIXES, type PlanGame, routePlan, setMode } from "../src/index.ts";
import { entitiesOf, ledgerOf, traceNamed } from "./shadow-support.ts";

const FORMS: FormTable = { schema_version: 1, showdown_commit: "0".repeat(40), format_id: "f", item_formes: {}, changers: [], move_changers: [], battle_formes: {}, abilities: {}, reached: {}, unbounded: [] };
const trace = traceNamed("x");
const KNOWN = trace.teams.p1;
const OTHER = trace.teams.p2;
// A third team with a move no ledger entity names.
const NOVEL = KNOWN.map((set, i) => (i === 0 ? { ...set, moves: [...set.moves.slice(1), "Brand New Move"] } : set));
const POOL = [KNOWN, OTHER, NOVEL];
const PAIR = `policy:${"a".repeat(64)}`;
const FRESH_POOL = "9".repeat(64); // shadow-support's fresh corpus

let ledger: BackendAdmission;
beforeAll(() => {
  ledger = ledgerOf([{ count: 60, entities: [...entitiesOf(trace), "move:struggle"] }]);
});

const game = (n: number, teams: [number, number], actors: [string, string] = [PAIR, PAIR]): PlanGame => ({ game: n, teams: { p1: teams[0], p2: teams[1] }, actors: { p1: actors[0], p2: actors[1] } });

describe("routePlan", () => {
  it("routes a game whose entities are all admitted and whose seats are native actors", () => {
    const out = routePlan({ games: [game(0, [0, 1]), game(1, [1, 0], [PAIR, "random-legal@v1"]), game(2, [0, 0], ["actor-rule@v1", PAIR])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    expect(out.routes.map((r) => r.route)).toEqual(["native", "native", "native"]);
    expect(out.counts).toEqual({ games: 3, native: 3, showdown: 0, reasons: [], details: [] });
  });

  it("sends a game with an unadmitted entity to Showdown, naming the entity", () => {
    const out = routePlan({ games: [game(0, [0, 2])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    expect(out.routes[0]).toEqual({ game: 0, route: "showdown", reason: "entity", detail: "move:brandnewmove" });
    expect(out.counts.reasons).toEqual([{ reason: "entity", count: 1 }]);
  });

  it("sends a game with a seat that has no native actor to Showdown as scripted_actor (damage-aware until its port is admitted)", () => {
    const out = routePlan({ games: [game(0, [0, 1], [PAIR, "damage-aware@v3"])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    expect(out.routes[0]).toEqual({ game: 0, route: "showdown", reason: "scripted_actor", detail: "damage-aware@v3" });
  });

  it("routes everything to Showdown in showdown mode, and counts reasons sorted", () => {
    const off = setMode(newStanding(ledger), { generation: 2, attempt: 1, at: 1_800_000_000 }, "showdown", "operator_off");
    const out = routePlan({ games: [game(0, [0, 1]), game(1, [0, 1])], standing: off, teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    expect(out.routes.map((r) => r.route === "showdown" && r.reason)).toEqual(["mode", "mode"]);
    expect(out.counts).toEqual({ games: 2, native: 0, showdown: 2, reasons: [{ reason: "mode", count: 2 }], details: [{ reason: "mode", detail: "", count: 2 }] });
    const mixed = routePlan({ games: [game(0, [0, 2]), game(1, [0, 1], [PAIR, "damage-aware@v3"]), game(2, [0, 2])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    expect(mixed.counts.reasons).toEqual([{ reason: "entity", count: 2 }, { reason: "scripted_actor", count: 1 }]);
    // The detail names what routed the game (the first unadmitted entity, the foreign actor id): the ticket-1684 breakdown reads these.
    expect(mixed.counts.details).toEqual([{ reason: "entity", detail: "move:brandnewmove", count: 2 }, { reason: "scripted_actor", detail: "damage-aware@v3", count: 1 }]);
  });

  it("is a function of each plan entry alone: order and neighbours change nothing", () => {
    const a = routePlan({ games: [game(0, [0, 1]), game(1, [0, 2])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    const b = routePlan({ games: [game(1, [0, 2]), game(0, [0, 1])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    expect(b.routes.slice().sort((x, y) => x.game - y.game)).toEqual(a.routes);
  });

  it("refuses a team index outside the pool and a repeated game", () => {
    expect(() => routePlan({ games: [game(0, [0, 9])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL })).toThrow("pool");
    expect(() => routePlan({ games: [game(0, [0, 1]), game(0, [1, 0])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL })).toThrow("twice");
  });

  it("takes the native actor prefixes as an option", () => {
    const only = routePlan({ games: [game(0, [0, 1], [PAIR, "random-legal@v1"])], standing: newStanding(ledger), teams: POOL, forms: FORMS, native_actors: ["policy:"], pool_hash: FRESH_POOL });
    expect(only.routes[0]).toEqual({ game: 0, route: "showdown", reason: "scripted_actor", detail: "random-legal@v1" });
  });

  it("under routing_format 1 sends a game holding a listed, unadmitted pair to Showdown", () => {
    const pairLedger = ledgerOf([
      { count: 60, entities: [...entitiesOf(trace), "move:struggle"] },
      { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] },
      { count: 25, entities: ["ability:p"] },
      { count: 25, entities: ["ability:q"] },
    ]);
    const withAbilities = KNOWN.map((set, i) => ({ ...set, ability: i === 0 ? "P" : i === 1 ? "Q" : set.ability }));
    const out = routePlan({ games: [game(0, [0, 3])], standing: newStanding(pairLedger), teams: [...POOL, withAbilities], forms: FORMS, pool_hash: FRESH_POOL });
    expect(out.routes[0]).toEqual({ game: 0, route: "showdown", reason: "pair", detail: "ability:p|ability:q" });
  });

  it("reads a foreign actor in seat p1 as well as p2", () => {
    const out = routePlan({ games: [game(0, [0, 1], ["damage-aware@v3", PAIR])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    expect(out.routes[0]).toEqual({ game: 0, route: "showdown", reason: "scripted_actor", detail: "damage-aware@v3" });
  });

  it("passes the forms table through: a reachable forme the ledger lacks sends the game to Showdown", () => {
    const forms: FormTable = { ...FORMS, reached: Object.fromEntries(entitiesOf(trace).filter((id) => id.startsWith("species:")).map((id) => [id, ["species:brandnewforme"]])) };
    const plain = routePlan({ games: [game(0, [0, 1])], standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL });
    const withForms = routePlan({ games: [game(0, [0, 1])], standing: newStanding(ledger), teams: POOL, forms, pool_hash: FRESH_POOL });
    expect(plain.routes[0]?.route).toBe("native");
    expect(withForms.routes[0]?.route).toBe("showdown");
  });

  it("under routing_format 2 admits a game with an unadmitted listed pair (entities only)", () => {
    const pairLedger = ledgerOf([
      { count: 60, entities: [...entitiesOf(trace), "move:struggle"] },
      { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] },
      { count: 25, entities: ["ability:p"] },
      { count: 25, entities: ["ability:q"] },
    ]);
    const withAbilities = KNOWN.map((set, i) => ({ ...set, ability: i === 0 ? "P" : i === 1 ? "Q" : set.ability }));
    const standing = newStanding(pairLedger, "native", { routing_format: 2, tier: pairLedger.tier as NonNullable<BackendAdmission["tier"]>, experiment_arm: true });
    const out = routePlan({ games: [game(0, [0, 3])], standing, teams: [...POOL, withAbilities], forms: FORMS, pool_hash: FRESH_POOL });
    expect(out.routes[0]).toEqual({ game: 0, route: "native" });
  });

  it("refuses a routing_format 1 plan whose pool is not the pool the ledger's fresh corpus was drawn from (format 2 stays allowed)", () => {
    const games = [game(0, [0, 1])];
    expect(routePlan({ games, standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: FRESH_POOL }).routes[0]?.route).toBe("native");
    expect(() => routePlan({ games, standing: newStanding(ledger), teams: POOL, forms: FORMS, pool_hash: "8".repeat(64) })).toThrow("another pool");
    const two = newStanding(ledger, "native", { routing_format: 2, tier: ledger.tier as NonNullable<BackendAdmission["tier"]>, experiment_arm: true });
    expect(routePlan({ games, standing: two, teams: POOL, forms: FORMS, pool_hash: "8".repeat(64) }).routes[0]?.route).toBe("native");
    // No pool hash given (an untyped caller): format 1 is refused, not silently unchecked.
    expect(() => routePlan({ games, standing: newStanding(ledger), teams: POOL, forms: FORMS } as never)).toThrow("another pool");
  });

  it("refuses a pool set whose gender the trace contract does not hold", () => {
    const odd = KNOWN.map((set, i) => (i === 0 ? { ...set, gender: "X" } : set));
    expect(() => routePlan({ games: [game(0, [0, 3])], standing: newStanding(ledger), teams: [...POOL, odd], forms: FORMS, pool_hash: FRESH_POOL })).toThrow("gender");
  });

  it("names the native actors as data: the pair, random-legal and actor-rule, not damage-aware", () => {
    expect(NATIVE_ACTOR_PREFIXES).toEqual(["actor-rule@", "policy:", "random-legal@"]);
  });
});

describe("detailCounts", () => {
  it("fails closed on a reason it does not know", () => {
    expect(() => detailCounts([{ game: 0, route: "showdown", reason: "mystery" as never }])).toThrow("does not know");
    expect(detailCounts([{ game: 0, route: "native" }])).toEqual([]);
  });
});
