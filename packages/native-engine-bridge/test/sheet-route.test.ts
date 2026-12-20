// The engine entities an opponent_sheet game can ask about: the twin of the native rows' `RowEncoder::unadmitted`, held equal to it by the shared
// fixture (the Rust test `the_screen_names_what_the_shared_fixture_lists` reads the same file), and the router that sends such games to Showdown.
import { readFileSync } from "node:fs";
import type { FormTable } from "@areneon/differential/battle";
import type { PokemonSet } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { foeEntities, newStanding, type PlanGame, routePlan, RoutePlanError, SheetRouteError, type SheetRouteData, setEntities, sheetEntities } from "../src/index.ts";
import { entitiesOf, ledgerOf, traceNamed } from "./shadow-support.ts";

const ROOT = new URL("../../../", import.meta.url);
const read = <T = Record<string, never>>(path: string): T => JSON.parse(readFileSync(new URL(path, ROOT), "utf8")) as T;
const format = read<{ format_id: string }>("config/regulation/active.json").format_id;
const reference = read<{ prior: string }>("fixtures/native-loop/belief-blocks.json");
const DATA: SheetRouteData = { prior: read<SheetRouteData["prior"]>(`config/opponent-model/${format}/${reference.prior}`), vocabulary: read<SheetRouteData["vocabulary"]>(`fixtures/showdown/${format}/team-vocabulary.json`) };
const FIXTURE = read<{ cases: { own: PokemonSet[]; foe: PokemonSet[]; entities: string[] | null }[] }>("fixtures/native-loop/sheet-route.json");

describe("sheetEntities", () => {
  it("lists what the shared fixture lists, and refuses a species the belief does not know", () => {
    expect(FIXTURE.cases.length).toBeGreaterThan(10);
    for (const c of FIXTURE.cases) {
      if (c.entities === null) expect(() => sheetEntities(c.own, c.foe, DATA)).toThrow(SheetRouteError);
      else expect(sheetEntities(c.own, c.foe, DATA)).toEqual(c.entities);
    }
  });

  it("names the own team's sets and every forme of the foe's species", () => {
    const [first] = FIXTURE.cases;
    const own = first?.own[0] as PokemonSet;
    const listed = sheetEntities(first?.own as PokemonSet[], first?.foe as PokemonSet[], DATA);
    expect(listed).toEqual([...listed].sort());
    expect(listed).toContain(`ability:${own.ability.toLowerCase().replace(/[^a-z0-9]/g, "")}`);
    expect(listed.some((e) => e.startsWith("move:"))).toBe(true);
  });
});

const FORMS: FormTable = { schema_version: 1, showdown_commit: "0".repeat(40), format_id: "f", item_formes: {}, changers: [], move_changers: [], battle_formes: {}, abilities: {}, reached: {}, unbounded: [] };
const POLICY = `policy:${"a".repeat(64)}`;
const game = (n: number, teams: [number, number], actors: [string, string]): PlanGame => ({ game: n, teams: { p1: teams[0], p2: teams[1] }, actors: { p1: actors[0], p2: actors[1] } });

describe("routePlan with the sheet screen", () => {
  const trace = traceNamed("x");
  const teams = [trace.teams.p1, trace.teams.p2] as unknown as PokemonSet[][];
  const standing = (extra: string[]) => newStanding(ledgerOf([{ count: 60, entities: [...entitiesOf(trace), "move:struggle", ...extra] }]));
  const one = (data: SheetRouteData | undefined, actors: [string, string], extra: string[]) => routePlan({ games: [game(0, [0, 1], actors)], standing: standing(extra), teams, forms: FORMS, pool_hash: "9".repeat(64), ...(data === undefined ? {} : { sheet: data }) }).routes[0];

  const SYNTHETIC: SheetRouteData = {
    prior: { species: [] } as unknown as SheetRouteData["prior"],
    vocabulary: { roster: teams.flat().map((s) => ({ id: s.species.toLowerCase().replace(/[^a-z0-9]/g, ""), abilities: ["telepathy"], moves: ["Imaginary"], dex_number: 0 })) } as unknown as SheetRouteData["vocabulary"],
  };

  it("sends a learned seat's game to Showdown when a block can ask about an entity the ledger does not admit", () => {
    expect(one(undefined, [POLICY, POLICY], [])).toEqual({ game: 0, route: "native" });
    expect(one(SYNTHETIC, [POLICY, POLICY], [])).toMatchObject({ route: "showdown", reason: "entity", detail: "ability:telepathy" });
    expect(one(SYNTHETIC, [POLICY, POLICY], ["ability:telepathy", "move:imaginary"])).toEqual({ game: 0, route: "native" });
  });

  it("screens only the seats that read blocks", () => {
    expect(one(SYNTHETIC, ["random-legal@v1", "random-legal@v1"], [])).toEqual({ game: 0, route: "native" });
  });

  it("routes a game whose opponent species the belief does not know, with the reason sheet", () => {
    const none: SheetRouteData = { prior: { species: [] } as unknown as SheetRouteData["prior"], vocabulary: { roster: [] } as unknown as SheetRouteData["vocabulary"] };
    expect(one(none, [POLICY, POLICY], [])).toEqual({ game: 0, route: "showdown", reason: "sheet", detail: "unknown_species" });
  });
});

describe("routePlan fails closed without the sheet data", () => {
  const trace = traceNamed("x");
  const teams = [trace.teams.p1, trace.teams.p2] as unknown as PokemonSet[][];
  const run = (actors: [string, string], extra: Record<string, unknown>) =>
    routePlan({ games: [game(0, [0, 1], actors)], standing: newStanding(ledgerOf([{ count: 60, entities: [...entitiesOf(trace), "move:struggle"] }])), teams, forms: FORMS, pool_hash: "9".repeat(64), ...extra });

  it("throws when a learned seat reads opponent_sheet and no sheet data is given", () => {
    expect(() => run([POLICY, POLICY], { opponent_sheet: true })).toThrow(RoutePlanError);
    expect(() => run(["random-legal@v1", POLICY], { opponent_sheet: true })).toThrow(RoutePlanError);
  });

  it("does not throw for a plan with no learned seat, or for a run that reads no blocks", () => {
    expect(run(["random-legal@v1", "random-legal@v1"], { opponent_sheet: true }).routes[0]?.route).toBe("native");
    expect(run([POLICY, POLICY], {}).routes[0]?.route).toBe("native");
  });
});

describe("the entities of a set and of a foe's formes, edge by edge", () => {
  const blank = { name: "", species: "", item: "", ability: "", moves: [] as string[], nature: "", gender: "", evs: {}, ivs: {}, level: 50 } as unknown as PokemonSet;
  const data = (roster: unknown[], species: unknown[] = []): SheetRouteData => ({ prior: { species } as unknown as SheetRouteData["prior"], vocabulary: { roster } as unknown as SheetRouteData["vocabulary"] });

  it("names the species by the set's name when it has no species, and refuses a set with neither", () => {
    expect(setEntities({ ...blank, name: "Mr. Mime" })).toEqual(["species:mrmime"]);
    expect(() => setEntities(blank)).toThrow(SheetRouteError);
    expect(() => foeEntities(blank, data([]))).toThrow(SheetRouteError);
  });

  it("lists an ability, an item and every move of a set that has them, and skips an empty ability or item", () => {
    expect(setEntities({ ...blank, species: "Garchomp", ability: "Rough Skin", item: "Life Orb", moves: ["Earthquake", "Protect"] }).sort()).toEqual(["ability:roughskin", "item:lifeorb", "move:earthquake", "move:protect", "species:garchomp"]);
  });

  it("reads a forme with no abilities and no moves as its species alone, and one with a required item and a first move in full", () => {
    const bare = data([{ id: "ditto", abilities: [], moves: [] }]);
    expect(foeEntities({ ...blank, species: "Ditto" }, bare)).toEqual(["species:ditto"]);
    const full = data([{ id: "gengarmega", abilities: ["shadowtag"], moves: ["Shadow Ball", "Protect"], required_item: "gengarite" }]);
    expect(foeEntities({ ...blank, species: "Gengar-Mega" }, full).sort()).toEqual(["ability:shadowtag", "item:gengarite", "move:shadowball", "species:gengarmega"]);
  });

  it("follows the prior's formes of a species, and a species the prior lacks stands for itself", () => {
    const roster = [
      { id: "a", abilities: ["x"], moves: ["Tackle"] },
      { id: "amega", abilities: ["y"], moves: ["Scratch"], required_item: "astone" },
    ];
    const prior = [{ id: "a", formes: [{ id: "a" }, { id: "amega" }] }];
    expect(foeEntities({ ...blank, species: "A" }, data(roster, prior)).sort()).toEqual(["ability:x", "ability:y", "item:astone", "move:scratch", "move:tackle", "species:a", "species:amega"]);
    expect(foeEntities({ ...blank, species: "A" }, data(roster)).sort()).toEqual(["ability:x", "move:tackle", "species:a"]);
    expect(() => foeEntities({ ...blank, species: "Zzz" }, data(roster))).toThrow(SheetRouteError);
  });
});
