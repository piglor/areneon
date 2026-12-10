// Entity routing (ADR-031 erratum E31-1, `routing_format` 2): listed unadmitted pairs raise a game's shadow weight instead of routing
// it to Showdown, an experiment arm at the provisional tier stops native play at its first difference, and the run counts what the
// pairs left exposed.
import { readFileSync } from "node:fs";
import { GOLDEN_FORMAT, PINNED_SHOWDOWN_COMMIT, readFormTable } from "@areneon/showdown-bridge";
import { fileURLToPath } from "node:url";
import { type BackendAdmission, readBackendEvents, readRoutingForm, type RoutingPolicy, routingForm, routingView } from "@areneon/differential";
import { routingEntities, teamEntities } from "@areneon/differential/battle";
import { beforeAll, describe, expect, it } from "vitest";
import {
  afterShadow,
  exposureOf,
  gameWeight,
  MAX_WEIGHT,
  newStanding,
  PAIR_WEIGHT,
  routeEntities,
  routeGame,
  runShadow,
  sumExposure,
  THIN_EXERCISED,
  freshExercised,
  unadmittedPairs,
  weightedShadowSample,
} from "../src/index.ts";
import { BACKEND, classes, echo, entitiesOf, ledgerOf, reportOf, traceNamed } from "./shadow-support.ts";

const TEAM = entitiesOf(traceNamed("x"));
const ARM: RoutingPolicy = { routing_format: 2, tier: "provisional", experiment_arm: true };
const FORMAT_1: RoutingPolicy = { routing_format: 1, tier: "provisional", experiment_arm: false };
let ledger: BackendAdmission;
beforeAll(() => {
  // Every entity of the sample trace is admitted, plus a listed pair (ability:p, ability:q) that is not: both are admitted, never co-exercised.
  ledger = ledgerOf([
    { count: 60, entities: TEAM },
    { count: 22, entities: ["ability:p", "ability:q"], exercised: ["ability:p"] },
    { count: 120, entities: ["ability:p"] },
    { count: 120, entities: ["ability:q"] },
    { count: 120, entities: ["ability:r"] },
  ]);
});
const at = (generation: number, attempt = 1) => ({ generation, attempt, at: 1_800_000_000 + generation * 100 + attempt });

describe("routing", () => {
  it("routes a game with a listed unadmitted pair native under format 2 and to Showdown under format 1", () => {
    const pair = ["ability:p", "ability:q"];
    expect(routeGame(newStanding(ledger, "native", ARM), pair)).toEqual({ route: "native" });
    expect(routeGame(newStanding(ledger, "native", FORMAT_1), pair)).toEqual({ route: "showdown", reason: { pair: ["ability:p", "ability:q"] } });
    expect(routeGame(newStanding(ledger), pair)).toMatchObject({ route: "showdown" });
  });
  it("still sends a game with an unadmitted entity, or in Showdown mode, to Showdown", () => {
    const standing = newStanding(ledger, "native", ARM);
    expect(routeGame(standing, [...TEAM, "move:new"])).toEqual({ route: "showdown", reason: { entity: "move:new" } });
    expect(routeGame(newStanding(ledger, "showdown", ARM), TEAM)).toEqual({ route: "showdown", reason: "mode" });
  });
  it("refuses a routing policy the ledger does not carry", () => {
    expect(() => newStanding(ledger, "native", { ...ARM, tier: "full" })).toThrow("declares tier full");
    expect(() => newStanding(ledger, "native", { ...ARM, experiment_arm: false })).toThrow("experiment arm");
  });
});

describe("routing from the committed routing form alone", () => {
  const view = () => routingView(routingForm(ledger));
  it("answers as the full ledger does under format 2", () => {
    for (const entities of [TEAM, ["ability:p", "ability:q"], [...TEAM, "move:new"], ["ability:r"]]) {
      expect(routeEntities(view(), "native", entities)).toEqual(routeGame(newStanding(ledger, "native", ARM), entities));
    }
    expect(routeEntities(view(), "showdown", TEAM)).toEqual({ route: "showdown", reason: "mode" });
  });
  it("gives the shadow weight the full ledger gives", () => {
    const entities = ["ability:p", "ability:q", "ability:r", "move:new"];
    expect(gameWeight(entities, view().exercised, view().pairs)).toBe(gameWeight(entities, freshExercised(ledger), unadmittedPairs(ledger)));
  });
});

describe("the shadow weight", () => {
  const seen = new Map([["move:rare", 25], ["move:common", 5000], ["ability:p", 5000], ["ability:q", 5000], ["ability:r", 5000]]);
  const pairs = new Map([["ability:p", ["ability:q", "ability:r"]]]);
  it("adds 10 per unadmitted listed pair of the game's own entities", () => {
    expect(PAIR_WEIGHT).toBe(10);
    expect(gameWeight(["ability:p", "ability:q"], seen, pairs)).toBe(1 + 10);
    expect(gameWeight(["ability:q", "ability:p", "ability:r"], seen, pairs)).toBe(1 + 20);
    expect(gameWeight(["ability:p", "ability:p", "ability:q"], seen, pairs)).toBe(1 + 10);
    expect(gameWeight(["ability:q", "ability:r"], seen, pairs)).toBe(1);
  });
  it("adds to the thin-entity term, is capped, and is the old weight without a pair set", () => {
    expect(gameWeight(["move:rare", "ability:p", "ability:q"], seen, pairs)).toBe(1 + THIN_EXERCISED - 25 + 10);
    expect(gameWeight(["move:rare", "ability:p", "ability:q"], seen)).toBe(1 + THIN_EXERCISED - 25);
    const many = new Map([["a", Array.from({ length: 120_000 }, (_, i) => `b${i}`)]]);
    expect(gameWeight(["a", ...Array.from({ length: 120_000 }, (_, i) => `b${i}`)], seen, many)).toBe(MAX_WEIGHT);
  });
  it("lists the ledger's unadmitted listed pairs, once per ledger", () => {
    expect([...unadmittedPairs(ledger)]).toEqual([["ability:p", ["ability:q"]]]);
    expect(unadmittedPairs(ledger)).toBe(unadmittedPairs(ledger));
  });
  it("makes the sample favour games with unadmitted pairs under format 2 only", () => {
    const games = Array.from({ length: 1000 }, (_, i) => ({ id: `game-${i}`, entities: i < 50 ? ["ability:p", "ability:q", "ability:r"] : ["ability:r"] }));
    const hits = (ids: string[]) => ids.filter((id) => Number(id.slice(5)) < 50).length;
    expect(hits(weightedShadowSample(games, ledger))).toBeLessThan(hits(weightedShadowSample(games, ledger, undefined, 2)));
    expect(weightedShadowSample(games, ledger, undefined, 1)).toEqual(weightedShadowSample(games, ledger));
    expect(hits(weightedShadowSample(games, ledger, undefined, 2))).toBeGreaterThan(10);
  });
});

describe("what the pairs left exposed", () => {
  const games = [
    { id: "a", entities: ["ability:p", "ability:q", "move:x"] },
    { id: "b", entities: ["ability:p", "ability:r"] },
    { id: "c", entities: ["ability:q", "ability:p", "ability:p"] },
  ];
  it("counts the native games with a pair, the pairs summed and the sampled share of those games", () => {
    expect(exposureOf(ledger, games, ["a", "b"])).toEqual({ native_games: 3, games_with_pairs: 2, pairs: 2, sampled_with_pairs: 1, sampled_share_ppm: 500_000 });
    expect(exposureOf(ledger, games, [])).toEqual({ native_games: 3, games_with_pairs: 2, pairs: 2, sampled_with_pairs: 0, sampled_share_ppm: 0 });
    expect(exposureOf(ledger, [{ id: "b", entities: ["ability:r"] }], ["b"])).toEqual({ native_games: 1, games_with_pairs: 0, pairs: 0, sampled_with_pairs: 0, sampled_share_ppm: 0 });
  });
  it("sums over attempts and generations, recomputing the share from the sums", () => {
    const one = exposureOf(ledger, games, ["a"]);
    const two = exposureOf(ledger, games, ["a", "c"]);
    expect(sumExposure([one, two])).toEqual({ native_games: 6, games_with_pairs: 4, pairs: 4, sampled_with_pairs: 3, sampled_share_ppm: 750_000 });
    expect(sumExposure([])).toEqual({ native_games: 0, games_with_pairs: 0, pairs: 0, sampled_with_pairs: 0, sampled_share_ppm: 0 });
  });
  it("is in the shadow report under format 2 only, from the sample the report took", async () => {
    const trace = traceNamed("g1");
    const game = { id: "g1", entities: [...entitiesOf(trace), "ability:p", "ability:q"] };
    const base = { generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: [game], ledger, classes, replay: async () => trace, recorded: () => echo(trace), backend_commit: BACKEND.backend_commit };
    expect((await runShadow(base))?.exposure).toBeUndefined();
    expect((await runShadow({ ...base, routing_format: 2 }))?.exposure).toEqual({ native_games: 1, games_with_pairs: 1, pairs: 1, sampled_with_pairs: 1, sampled_share_ppm: 1_000_000 });
  });
});

describe("an experiment arm at the provisional tier", () => {
  it("ends native play at the first shadow difference: ledger, taint, then a mode event, and the generation re-runs", async () => {
    const earlier = afterShadow(newStanding(ledger, "native", ARM), { ...at(2), report: null, entities: ["move:unrelated"] }).standing;
    const out = afterShadow(earlier, { ...at(4), report: await reportOf(ledger, 4, 1, "differs"), entities: TEAM });
    expect(out.decision).toEqual({ kind: "rerun", attempt: 2 });
    expect(out.standing.mode).toBe("showdown");
    expect(out.standing.events.map((e) => [e.kind, e.cause])).toEqual([["ledger", "shadow_difference"], ["mode", "arm_single_difference"]]);
    expect(out.standing.events.at(-1)).toMatchObject({ generation: 4, attempt: 1, backend_mode: "showdown" });
    expect(routeGame(out.standing, TEAM)).toEqual({ route: "showdown", reason: "mode" });
    readBackendEvents([...out.standing.events]);
  });
  it("taints the earlier generations that held a revoked entity, before the mode event", async () => {
    const earlier = afterShadow(newStanding(ledger, "native", ARM), { ...at(2), report: null, entities: [...TEAM] }).standing;
    const out = afterShadow(earlier, { ...at(4), report: await reportOf(ledger, 4, 1, "differs"), entities: TEAM });
    expect(out.standing.events.map((e) => e.kind)).toEqual(["ledger", "taint", "mode"]);
    expect(out.standing.tainted).toEqual([2]);
    readBackendEvents([...out.standing.events]);
  });
  it("does not stop for a reference limit: it revokes and re-runs natively with no taint", async () => {
    const out = afterShadow(newStanding(ledger, "native", ARM), { ...at(2), report: await reportOf(ledger, 2, 1, "limit"), entities: TEAM, classes: [{ game: "g2", class: "reference_limit" }] });
    expect(out.decision).toEqual({ kind: "rerun", attempt: 2 });
    expect(out.standing.mode).toBe("native");
    expect(out.standing.events.map((e) => [e.kind, e.cause])).toEqual([["ledger", "reference_limit"]]);
  });
  it("stops on a count mismatch, which is a difference like any other", async () => {
    const report = await reportOf(ledger, 5, 1, "equal");
    report.tally.count_mismatches = 1;
    expect(afterShadow(newStanding(ledger, "native", ARM), { ...at(5), report, entities: TEAM }).standing.mode).toBe("showdown");
  });
  it("is not the rule of a run that is no arm: format 1 keeps two consecutive generations", async () => {
    const out = afterShadow(newStanding(ledger, "native", FORMAT_1), { ...at(4), report: await reportOf(ledger, 4, 1, "differs"), entities: TEAM });
    expect(out.standing.mode).toBe("native");
    expect(out.standing.events.map((e) => e.cause)).toEqual(["shadow_difference"]);
  });
});

describe("a Mega forme's entities are routed on (the Shadow Tag gap), against the committed data", () => {
  // The engine's own form table and the full-tier ledger's routing form, both committed. The 7f8a2580 ledger (history, see below) leaves Shadow Tag
  // unadmitted (17 exercising steps, under the threshold of 20, with no difference), as the provisional ledger had it; Shadow Tag is
  // also taken out by hand so the gap holds whichever ledger is committed: Mega Gengar's species admitted and only its ability not,
  // so the refusal below is for the ability alone.
  // The committed form is history of the pin it was built at (7244fe8e): the live pin refuses it (see native-campaign-routing-form-commit.test.ts), so it is read here at its own.
  const LEDGER_PIN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";
  const root = (path: string) => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
  const forms = readFormTable(JSON.parse(readFileSync(root("fixtures/showdown/gen9championsvgc2026regmc/form-table.json"), "utf8")), { showdown_commit: PINNED_SHOWDOWN_COMMIT, format_id: GOLDEN_FORMAT });
  const committed = routingView(readRoutingForm(readFileSync(root("config/backends/gen9championsvgc2026regmc.native-battle.routing.jsonl"), "utf8"), { showdown_commit: LEDGER_PIN }));
  const view = { ...committed, admitted: new Set([...committed.admitted].filter((id) => id !== "ability:shadowtag")) };
  const team = (item: string) => ({ teams: { p1: [{ name: "", species: "Gengar", item, ability: "Cursed Body", moves: ["Protect", "Shadow Ball"] }], p2: [{ name: "", species: "Pikachu", item: "", ability: "Static", moves: ["Protect"] }] } }) as never;
  it("has Mega Gengar admitted and Shadow Tag not; the committed full ledger leaves Shadow Tag out", () => {
    expect(committed.admitted.has("ability:shadowtag")).toBe(false);
    expect(view.admitted.has("species:gengarmega")).toBe(true);
    expect(view.admitted.has("ability:shadowtag")).toBe(false);
    for (const id of teamEntities(team("Gengarite"))) expect(view.admitted.has(id), id).toBe(true);
  });
  it("routes a team holding Gengarite to Showdown for Shadow Tag alone, and the same team without the stone native", () => {
    expect(routeEntities(view, "native", routingEntities(team("Gengarite"), forms))).toEqual({ route: "showdown", reason: { entity: "ability:shadowtag" } });
    expect(routeEntities(view, "native", routingEntities(team(""), forms))).toEqual({ route: "native" });
    // the starting entities alone (the gap): the stone's team would have routed native
    expect(routeEntities(view, "native", teamEntities(team("Gengarite")))).toEqual({ route: "native" });
  });
  it("never routes a team holding a move whose reach no team bounds (Metronome) native, whatever the ledger says of the move", () => {
    const metronome = { teams: { p1: [{ name: "", species: "Pikachu", item: "", ability: "Static", moves: ["Protect", "Metronome"] }], p2: [] } } as never;
    const starting = routeEntities(view, "native", teamEntities(metronome));
    expect(starting.route === "native" || (starting.route === "showdown" && starting.reason !== "mode")).toBe(true);
    expect(routeEntities(view, "native", routingEntities(metronome, forms))).toEqual({ route: "showdown", reason: { entity: expect.stringMatching(/^(unbounded:move:metronome|move:metronome)$/) } });
    expect(routingEntities(metronome, forms)).toContain("unbounded:move:metronome");
  });
  it("weighs the widened entities in the shadow sample too", () => {
    const seen = view.exercised;
    expect(gameWeight(routingEntities(team("Gengarite"), forms), seen)).toBeGreaterThan(gameWeight(teamEntities(team("Gengarite")), seen));
  });
});
