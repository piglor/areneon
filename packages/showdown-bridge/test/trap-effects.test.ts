// The rule that lets a sheet rebuild leave out trapping scenarios that can only say "nothing": the committed table equals a fresh reading
// of the engine, every answer equals the scenario's own, and a reading that is wrong stops the process.
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { type Engine, EngineError, loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { checkScenario } from "../src/mechanics-scenario.ts";
import { type LeaveOut, leaveOutOf, readTrapEffects, replayedBlock, TrapEffectsError, trapEffectsPath } from "../src/trap-effects.ts";
import { createTrappingCheck, type TrapCandidate, type TrappingCheckPort } from "../src/trapping-check.ts";
import { cases } from "./world-builder-support.ts";

const engine = loadEngine();
const vocabulary = goldenTeamVocabulary();
const context = { engine, vocabulary, scenario_id: checkScenario(engine, loadMechanicsConfig(GOLDEN_FORMAT)) };
const table = readTrapEffects(engine, GOLDEN_FORMAT);
const root = mkdtempSync(join(tmpdir(), "trap-effects-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

type Own = Pick<ReturnType<typeof cases>[number]["input"], "request" | "team" | "state">;
const checkOf = (own: Own, leave_out?: LeaveOut): TrappingCheckPort => createTrappingCheck({ ...context, leave_out }, { request: own.request, team: own.team, state: own.state }) as TrappingCheckPort;
const rule = (): LeaveOut => leaveOutOf(engine, GOLDEN_FORMAT) as LeaveOut;

/** The own sides of the committed cases whose request showed no flag, one of each. */
const sides = [
  ...new Map(
    cases()
      .map(({ input }) => input)
      .filter((own) => createTrappingCheck(context, { request: own.request, team: own.team, state: own.state })?.observed.every((level) => level === 0) === true)
      .map((own) => [JSON.stringify(own.request.side.pokemon), own as Own]),
  ).values(),
];
const candidates: TrapCandidate[] = vocabulary.roster.flatMap((r) => r.abilities.map((ability) => ({ species: r.id, ability, item: r.required_item ?? null })));
const shadow = candidates.find((c) => c.ability === "shadowtag") as TrapCandidate;
const plain = candidates.find((c) => rule().clear("abilities", c.ability) && c.item === null) as TrapCandidate;

/** An engine whose mod reads differently; its battles are the real ones. */
function engineReading(change: (dex: Record<string, unknown>) => Record<string, unknown>): Engine {
  const { sim } = engine;
  const mod = (name: string) => {
    const { abilities, items, moves, species, conditions, data } = sim.Dex.mod(name) as unknown as Record<string, unknown>;
    return change({ abilities, items, moves, species, conditions, data });
  };
  return { ...engine, sim: { ...sim, Dex: { formats: sim.Dex.formats, mod } } } as unknown as Engine;
}
const listed = (effect: object): string[] => readTrapEffects(engineReading((dex) => ({ ...dex, abilities: { all: () => [{ id: "planted", ...effect }] } })), GOLDEN_FORMAT).abilities;

describe("the table of the engine's effects", () => {
  it("is the committed one byte for byte, and names the pinned commit", () => {
    expect(readFileSync(trapEffectsPath(GOLDEN_FORMAT), "utf8")).toBe(`${JSON.stringify(table, null, 2)}\n`);
    expect(table.showdown_commit).toBe(engine.commit);
    expect([table.fields, table.rules]).toEqual([[], []]);
  });

  it("holds every effect with a trap handler, those that start a condition with one, and those that exchange an ability, an item or a forme", () => {
    expect(table.abilities).toEqual(expect.arrayContaining(["arenatrap", "magnetpull", "shadowtag", "runaway", "commander", "trace", "imposter", "mummy", "symbiosis"]));
    expect(table.items).toContain("shedshell");
    expect(table.moves).toEqual(expect.arrayContaining(["meanlook", "octolock", "ingrain", "fairylock", "whirlpool", "infestation"]));
  });

  it.each<[string, object, boolean]>([
    ["a handler of a trap event", { onAnyTrapPokemon: () => undefined }, true],
    ["one in its own condition", { condition: { onMaybeTrapPokemon: () => undefined } }, true],
    ["code that sets the flag", { onStart: (pokemon: { trapped: boolean }) => (pokemon.trapped = true) }, true],
    ["a condition with a handler", { onStart: (pokemon: { addVolatile(id: string): void }) => pokemon.addVolatile("partiallytrapped") }, true],
    ["a condition named in its data", { self: { volatileStatus: "partiallytrapped" } }, true],
    ["a condition its code does not name", { onStart: (pokemon: { addVolatile(id: string): void; id: string }) => pokemon.addVolatile(pokemon.id) }, true],
    ["a slot condition its code does not name", { onStart: (side: { addSlotCondition(at: number, id: string): void; id: string }) => side.addSlotCondition(0, side.id) }, true],
    ["an exchange of abilities", { onStart: (pokemon: { setAbility(id: string): void }) => pokemon.setAbility("levitate") }, true],
    ["a condition without a handler", { onStart: (pokemon: { addVolatile(id: string): void }) => pokemon.addVolatile("flinch") }, false],
    ["reading the flag", { onStart: (pokemon: { trapped: boolean }) => pokemon.trapped === true }, false],
    ["nothing of the kind", { onStart: () => undefined, desc: "a text" }, false],
  ])("%s", (_name, effect, wanted) => {
    expect(listed(effect)).toEqual(wanted ? ["planted"] : []);
  });

  it("refuses an unknown format", () => {
    expect(() => readTrapEffects(engine, "gen9nothing")).toThrow(EngineError);
  });
});

describe("whether a process has the rule", () => {
  const write = (name: string, value: object): string => {
    const at = join(root, name);
    mkdirSync(join(at, GOLDEN_FORMAT), { recursive: true });
    writeFileSync(trapEffectsPath(GOLDEN_FORMAT, at), JSON.stringify(value));
    return at;
  };
  it("needs a committed table that this engine reads the same", () => {
    expect(leaveOutOf(engine, GOLDEN_FORMAT, { root: write("same", table) })).toBeDefined();
    expect(leaveOutOf(engine, GOLDEN_FORMAT, { root: join(root, "none") })).toBeUndefined();
    expect(leaveOutOf(engine, GOLDEN_FORMAT, { root: write("less", { ...table, abilities: table.abilities.slice(1) }) })).toBeUndefined();
    expect(leaveOutOf(engine, GOLDEN_FORMAT, { root: write("commit", { ...table, showdown_commit: "0".repeat(40) }) })).toBeUndefined();
  });

  it("is off for a format with a rule or a terrain that traps, also when the table says so", () => {
    const { sim } = engine;
    const formats = { get: (id: string) => sim.Dex.formats.get(id), getRuleTable: (format: never) => new Map([...(sim.Dex.formats.getRuleTable(format) as unknown as Map<string, string>), ["noswitching", ""]]) };
    const ruled = { ...engine, sim: { ...sim, Dex: { formats, mod: (name: string) => sim.Dex.mod(name) } } } as unknown as Engine;
    expect(readTrapEffects(ruled, GOLDEN_FORMAT).rules).toEqual(["noswitching"]);
    expect(leaveOutOf(ruled, GOLDEN_FORMAT, { root: write("rule", readTrapEffects(ruled, GOLDEN_FORMAT)) })).toBeUndefined();
    const terrain = engineReading((dex) => ({ ...dex, moves: { all: () => [{ id: "planted", terrain: "planted", condition: { onTrapPokemon: () => undefined } }] } }));
    expect(readTrapEffects(terrain, GOLDEN_FORMAT).fields).toEqual(["planted"]);
  });

  it("knows no effect that the engine does not have", () => {
    const { clear } = rule();
    expect(clear("abilities", "nosuchability")).toBe(false);
    expect(clear("items", "shedshell")).toBe(false);
    expect(clear("items", "leftovers")).toBe(true);
  });
});

/** An own side for which `plain` may be left out, so that only what a test changes can keep it in. */
const quietSide = (also: (own: Own) => boolean = () => true): Own =>
  sides.find((side) => {
    const seen = rule();
    checkOf(side, seen).shows(plain);
    return seen.counts.replayed === 1 && also(side);
  }) as Own;

describe("a check that may leave scenarios out", () => {
  it("gives the scenario's own answer for every candidate of the roster over the committed own sides", () => {
    expect(sides.length).toBeGreaterThan(20);
    const step = Math.ceil(sides.length / 12);
    const leave_out = rule();
    // As if every candidate had been met: nothing but the engine's data says which scenario is left out.
    for (const c of candidates) leave_out.confirmed.add(`${context.scenario_id}|${c.species}|${c.ability}|${c.item ?? ""}`);
    let flags = 0;
    for (const [k, own] of sides.entries()) {
      // Every candidate meets at least eleven own sides, and every own side a share of the candidates.
      const [check, reference] = [checkOf(own, leave_out), checkOf(own)];
      for (const c of candidates.filter((_, i) => i % step === k % step)) {
        const wanted = reference.shows(c);
        expect(check.shows(c), `${c.species} with ${c.ability}`).toEqual(wanted);
        if (wanted.some((level) => level > 0)) flags += 1;
      }
    }
    console.log(`trap effects: ${sides.length} own sides, ${candidates.length} candidates, ${leave_out.counts.skipped} left out, ${flags} with a flag`);
    expect(flags).toBeGreaterThan(0);
    expect(leave_out.counts.skipped).toBeGreaterThan(1000);
    expect(leave_out.counts.replayed).toBe(0);
  }, 400_000);

  it("plays a candidate's first scenario on an engine, leaves out the later ones and plays them when asked to", () => {
    const own = quietSide();
    const leave_out = rule();
    checkOf(own, leave_out).shows(plain);
    expect(leave_out.counts).toEqual({ skipped: 0, replayed: 1 });
    const check = checkOf(own, leave_out);
    expect(check.shows(plain)).toEqual(check.observed);
    expect(leave_out.counts).toEqual({ skipped: 1, replayed: 1 });
    expect(check.replay()).toBe(1);
    expect(check.replay()).toBe(0);
    expect(leave_out.counts).toEqual({ skipped: 0, replayed: 2 });
    expect(checkOf(own).replay()).toBe(0);
  });

  it("plays every scenario when an own Pokemon holds an item or an ability it got in the battle, or the candidate is listed or unknown", () => {
    const leave_out = rule();
    const own = quietSide((side) => {
      const { item } = side.request.side.pokemon[0] as { item: string };
      return item !== "" && item !== "leftovers";
    });
    const holding = (change: object): Own => ({ ...own, request: { ...own.request, side: { ...own.request.side, pokemon: own.request.side.pokemon.map((entry, i) => (i === 0 ? { ...entry, ...change } : entry)) } } as Own["request"] });
    checkOf(holding({ item: "leftovers" }), leave_out).shows(plain);
    checkOf(holding({ ability: "illuminate", baseAbility: "illuminate" }), leave_out).shows(plain);
    checkOf(own, leave_out).shows(shadow);
    checkOf(own, leave_out).shows({ species: "notaspecies", ability: plain.ability, item: null });
    checkOf(own, leave_out).shows({ ...plain, item: "nosuchitem" });
    expect(leave_out.counts).toEqual({ skipped: 0, replayed: 0 });
    // An item that is gone can take part in nothing.
    checkOf(holding({ item: "" }), leave_out).shows(plain);
    expect(leave_out.counts).toEqual({ skipped: 0, replayed: 1 });
  });

  it("throws when the reading missed a handler: at the candidate's first scenario, and in a replayed block after that", () => {
    const blind = (): LeaveOut => ({ ...rule(), clear: () => true });
    const own = quietSide((side) => checkOf(side).shows(shadow).some((level) => level > 0));
    expect(() => checkOf(own, blind()).shows(shadow)).toThrow(TrapEffectsError);
    const met = blind();
    met.confirmed.add(`${context.scenario_id}|${shadow.species}|${shadow.ability}|${shadow.item ?? ""}`);
    const check = checkOf(own, met);
    expect(check.shows(shadow)).toEqual(check.observed);
    expect(() => check.replay()).toThrow(TrapEffectsError);
  });
});

it("a fixed share of the blocks is replayed, by their hash alone", () => {
  const hashes = Array.from({ length: 20_000 }, (_, i) => i.toString(16).padStart(64, "0"));
  const chosen = hashes.filter((hash) => replayedBlock(hash));
  expect(chosen.length).toBeGreaterThan(300);
  expect(chosen.length).toBeLessThan(500);
  expect(hashes.filter((hash) => replayedBlock(hash))).toEqual(chosen);
  expect([replayedBlock("a", 0), replayedBlock("a", 1_000_000)]).toEqual([false, true]);
});
