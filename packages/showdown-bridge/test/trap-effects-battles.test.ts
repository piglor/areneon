// The rule that leaves trapping scenarios out (`trap-effects.ts`) while an ability, a type or an item changes in a real battle: before
// the change, at the first request after it and one turn later, for both sides, every answer equals the scenario's own.
import { describe, expect, it } from "vitest";
import { loadEngine, type PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { checkScenario } from "../src/mechanics-scenario.ts";
import { runBattle } from "../src/runner.ts";
import type { TeamVocabulary } from "../src/team-vocabulary.ts";
import { type LeaveOut, leaveOutOf } from "../src/trap-effects.ts";
import { createTrappingCheck, type TrapCandidate, type TrappingCheckPort } from "../src/trapping-check.ts";
import { inputAtLastRequest, toId } from "./world-builder-support.ts";

const engine = loadEngine();
const listed = goldenTeamVocabulary();
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GOLDEN_FORMAT).mod);
interface Species {
  id: string;
  name: string;
  types: string[];
  abilities: Record<string, string>;
  baseSpecies: string;
  gender?: string;
  exists: boolean;
}
const speciesOf = (id: string): Species => dex.species.get(id) as unknown as Species;
// A trap that a type or a raised position escapes: no species of the roster has it, so one of the engine's is added.
const DIGGER = { id: "dugtrio", abilities: ["arenatrap", "sandveil"], moves: ["protect"] };
const vocabulary = { ...listed, roster: [...listed.roster, DIGGER] } as unknown as TeamVocabulary;
const context = { engine, vocabulary, scenario_id: checkScenario(engine, loadMechanicsConfig(GOLDEN_FORMAT)) };
const candidates: TrapCandidate[] = vocabulary.roster.flatMap((r) => r.abilities.map((ability) => ({ species: r.id, ability, item: r.required_item ?? null })));
const trappers = candidates.filter(({ species }) => species === "gengarmega" || species === DIGGER.id);

const set = (species: string, item: string, move: string): PokemonSet => ({
  // The name the requests show: a forme is announced as its base species.
  name: speciesOf(species).baseSpecies,
  species: speciesOf(species).name,
  item: item === "" ? "" : dex.items.get(item).name,
  ability: speciesOf(species).abilities["0"] as string,
  moves: [...new Set([dex.moves.get(move).name, "Protect"])],
  nature: "Hardy",
  gender: "",
  evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 },
  ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
  level: 50,
});
/** A partner and a bench that change nothing. */
const REST = ["snorlax", "milotic", "incineroar", "sylveon", "umbreon", "arcanine"].map((species) => set(species, "", "protect"));
const teamOf = (lead: PokemonSet): PokemonSet[] => [lead, ...REST.filter(({ species }) => species !== lead.species).slice(0, 5)];

interface Asked {
  turn: number;
  item: string;
  species: string;
  ability: string;
  skipped: number;
  flags: number;
}

/** Plays three turns by `choose` and, at every move request of `player`, holds the rule's answers to the scenario's. */
async function watch(player: "p1" | "p2", own: PokemonSet, foe: PokemonSet, choose: (choices: readonly string[], turn: number, mine: boolean) => string | undefined): Promise<Asked[]> {
  const other = player === "p1" ? "p2" : "p1";
  const teams = { [player]: teamOf(own), [other]: teamOf(foe) } as Record<"p1" | "p2", PokemonSet[]>;
  const found: Asked[] = [];
  const leave_out = leaveOutOf(engine, GOLDEN_FORMAT) as LeaveOut;
  // As if every candidate had been met: the engine's data alone say what is left out.
  for (const c of candidates) leave_out.confirmed.add(`${context.scenario_id}|${c.species}|${c.ability}|${c.item ?? ""}`);
  const turns = { p1: 0, p2: 0 };
  const actor = (seat: "p1" | "p2") => (request: { phase: string; legal?: { choices: readonly string[] } | undefined }, ctx?: { channel: readonly string[] }): string => {
    const choices = request.legal?.choices ?? [];
    if (request.phase !== "move") return choices.find((c) => c.startsWith("team 1, 2")) ?? choices.find((c) => /^team 12/.test(c)) ?? (choices[0] as string);
    const turn = ++turns[seat];
    if (seat === player && ctx !== undefined) {
      const input = inputAtLastRequest(player, ctx.channel, teams[player], teams[other]);
      const make = (rule?: LeaveOut): TrappingCheckPort | null => (input === null ? null : createTrappingCheck({ ...context, leave_out: rule }, { request: input.request, team: input.team, state: input.state }));
      const [check, reference] = [make(leave_out), make()];
      const lead = input?.request.side.pokemon[0];
      if (check !== null && reference !== null && lead !== undefined) {
        const before = leave_out.counts.skipped;
        let flags = 0;
        for (const c of [...trappers, ...candidates.filter((_, i) => i % 97 === turn)]) {
          const wanted = reference.shows(c);
          expect(check.shows(c), `turn ${turn}: ${c.species} with ${c.ability}`).toEqual(wanted);
          if (wanted.some((level) => level > 0)) flags += 1;
        }
        found.push({ turn, item: lead.item, species: toId(lead.details.split(",")[0] as string), ability: (lead as { ability?: string }).ability ?? lead.baseAbility, skipped: leave_out.counts.skipped - before, flags });
      }
    }
    return choose(choices, turn, seat === player) ?? (choices[0] as string);
  };
  await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: `sodium,${"05".repeat(16)}`, teams, actors: { p1: actor("p1"), p2: actor("p2") } as never, maxTurns: 3 });
  return found;
}

const kind = ({ types, abilities }: Species): string =>
  [types.includes("Ghost"), types.includes("Flying"), ...["Levitate", "Shadow Tag", "Trace"].map((name) => Object.values(abilities).includes(name))].join();
/** Every Mega Evolution of the roster that brings or takes a trapping ability, a type or an ability that escapes one, or Trace. */
const megas = listed.roster.filter((r) => {
  const mega = speciesOf(r.id);
  return (mega as unknown as { isMega?: boolean }).isMega === true && listed.roster.some((b) => b.id === toId(mega.baseSpecies)) && kind(mega) !== kind(speciesOf(mega.baseSpecies));
});

describe.each(["p1", "p2"] as const)("the rule while things change, for %s", (player) => {
  it("covers Mega Evolutions that gain and that lose an escape or a trap", () => {
    expect(megas.map(({ id }) => id)).toEqual(expect.arrayContaining(["gengarmega", "absolmegaz", "delphoxmega", "pinsirmega", "altariamega", "gyaradosmega", "eelektrossmega", "gardevoirmega", "alakazammega"]));
  });

  it.each(megas.map((r) => [r.id, r.required_item as string] as const))("%s: before it evolves, right after and one turn later", async (mega, stone) => {
    // A forme of one gender (Meowstic) evolves from the species of that gender.
    const { baseSpecies, gender = "" } = speciesOf(mega);
    const sexed = speciesOf(`${toId(baseSpecies)}${gender.toLowerCase()}`);
    const base = gender !== "" && sexed.exists ? sexed.id : toId(baseSpecies);
    const protect = (choices: readonly string[], turn: number, mine: boolean): string | undefined => choices.find((c) => c.includes("mega") === (mine && turn === 1));
    const asked = await watch(player, { ...set(base, stone, "protect"), gender }, set("gengar", "gengarite", "protect"), protect);
    expect(asked.map(({ turn }) => turn)).toEqual([1, 2, 3]);
    expect(asked.map(({ species }) => species)).toEqual([base, mega, mega]);
  }, 60_000);

  it("against a foe that evolves into the trapping one, the flag it raises is judged as before", async () => {
    const asked = await watch(player, set("altaria", "", "protect"), set("gengar", "gengarite", "protect"), (choices, turn, mine) => choices.find((c) => c.includes("mega") === (!mine && turn === 1)));
    expect(asked.map(({ turn }) => turn)).toEqual([1, 2, 3]);
    expect(asked.every(({ flags }) => flags > 0)).toBe(true);
  }, 60_000);

  it("a Shed Shell keeps every scenario in; once it is knocked off, nothing it did is left", async () => {
    const asked = await watch(player, set("snorlax", "shedshell", "rest"), set("weavile", "", "knockoff"), (choices, _turn, mine) => choices.find((c) => (mine ? !c.includes("switch") : /move (knockoff|1) 1/.test(c))));
    expect(asked.map(({ turn }) => turn)).toEqual([1, 2, 3]);
    expect(asked.map(({ item }) => item)).toEqual(["shedshell", "", ""]);
    expect(asked[0]?.skipped).toBe(0);
    for (const { skipped } of asked.slice(1)) expect(skipped).toBeGreaterThan(0);
  }, 60_000);
});
