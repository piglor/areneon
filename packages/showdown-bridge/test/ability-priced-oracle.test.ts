/* eslint-disable @typescript-eslint/no-explicit-any */
// The ability `probe-damage/4` and `probe-damage-sheet/1` price each active Pokemon with, against the one it really has in the engine.
//
// Every committed game that has its seeds is played again with a spy on the live battle, which only this test reads: at every move request of both
// seats the features are built from that seat's own channel, and the ability in each damage query (declared, the Mega form's or the set's) is
// compared with the engine's. A player cannot know every ability, so differences remain; each is put to a cause, and only the causes the
// documentation names as limits are allowed. The damage itself is not asked: the answers are stand-ins, but for a status a set may block.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { createInterpreter, type PublicMon, type PublicState } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { candidateFeatures4G } from "../src/candidate-features-4.ts";
import { createFeatureMemo, FeatureBuildError, type FeatureConfigs } from "../src/candidate-features.ts";
import { candidateFeaturesSheetG } from "../src/candidate-features-sheet.ts";
import type { Engine, PokemonSet } from "../src/engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import type { ParsedMechanicsQuery } from "../src/mechanics-query.ts";
import { loadOpenSheetCorpus, OPEN_SHEET_FORMAT } from "../src/open-sheet-corpus.ts";
import { playerChannel } from "../src/player-channel.ts";
import { driveSync } from "../src/probe-batch.ts";
import { loadRandomCorpus, pendingFirstActor, playRandomBattle, type RandomBattleFile } from "../src/random-corpus.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import type { Actor } from "../src/runner.ts";
import { importPaste } from "../src/teams.ts";
import { config, engine, mechanics, snapshot, toId, vocabulary } from "./damage-aware-support.ts";

type Seat = "p1" | "p2";
type Spec = RandomBattleFile & { actors?: Record<Seat, "random-legal" | "pending-first"> };
type Combatant = { set: string; mega: boolean; ability?: string };
type Difference = { where: string; side: "own" | "opponent"; name: string; priced: string; real: string; cause: string };

const configs: FeatureConfigs = { vocabulary, config, mechanics, snapshot, data_class: "synthetic" };
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GOLDEN_FORMAT).mod) as any;

/** What the documentation names as limits: the channel does not say it, or names an ability without saying whose. */
const LIMITS = ["never_shown", "holder_unclear", "illusion", "unnamed_swap"];

/** The ability a query prices: the declared one, or what the set and its Mega Evolution give. */
function priced({ set, mega, ability }: Combatant): string {
  if (ability !== undefined) return ability;
  const [built] = importPaste(engine, set) as [PokemonSet];
  if (!mega) return toId(built.ability);
  const form = dex.species.all().find((one: any) => one.isMega && one.baseSpecies === dex.species.get(built.species).baseSpecies && [one.requiredItem, ...(one.requiredItems ?? [])].includes(built.item));
  return toId(form.abilities["0"]);
}

const inForce = (pokemon: any): string => (pokemon.ignoringAbility() ? "noability" : pokemon.ability);
const named = (line: string, foe: Seat, name: string): boolean => ["", "a", "b"].some((letter) => line.includes(`${foe}${letter}: ${name}`));

/** Why the price differs from the engine: from the engine's own record and the raw lines, without the module this tests. */
function causeOf(pokemon: any, battle: any, lines: readonly string[], foe: Seat, name: string, declared: boolean): string {
  if (pokemon.illusion) return "illusion";
  if (battle.getAllActive().some((one: any) => one.ability === "neutralizinggas")) return "neutralizinggas";
  const about = lines.filter((line) => named(line, foe, name));
  // Between allies the swap's line names no ability; what they have since cannot be told, until they enter again.
  if (about.some((line) => /^\|-activate\|[^|]*\|(move: )?Skill Swap\|\|\|/.test(line))) return "unnamed_swap";
  // Whoever sees a Mega form knows its ability.
  if (pokemon.species.isMega) return "mega";
  const naming = about.filter((line) => /ability|Skill Swap/i.test(line) && toId(line).includes(pokemon.ability));
  if (naming.length === 0) return pokemon.ability === toId(pokemon.set.ability) && !declared ? "never_shown" : "changed";
  // The other Pokemon of an item's or a healing's line may be the holder, or not.
  return naming.every((line) => /^\|-(item|heal)\|.*\[of\]/.test(line)) ? "holder_unclear" : "shown";
}

const totals = { requests: 0, refused: 0, compared: 0, declared: 0, mega: 0, causes: {} as Record<string, number> };

/** Every difference in one game. `change` lets a control price something else, and `declared` say that the query declared it. */
async function replay(spec: Spec, format: string, sheet: boolean, change: (ability: string, mon: PublicMon) => string = (ability) => ability, declared = false): Promise<Difference[]> {
  let stream: any = null;
  const Base = engine.sim.BattleStream as unknown as new () => object;
  class Spy extends Base {
    constructor() {
      super();
      // eslint-disable-next-line @typescript-eslint/no-this-alias
      stream = this;
    }
  }
  const spied: Engine = { ...engine, sim: { ...engine.sim, BattleStream: Spy as never } };
  const out: Difference[] = [];
  const actorFor = (seed: number): Actor => {
    const seat: Seat = spec.actor_seeds.p1 === seed ? "p1" : "p2";
    const inner = spec.actors?.[seat] === "pending-first" ? pendingFirstActor(seed) : randomLegalActor(seed);
    return (request, context) => {
      if (request.phase === "move" && request.legal !== undefined && context?.team !== undefined) look(seat, [...(context.channel as readonly string[])], context.team as never, [...request.legal.choices, ...request.legal.pending]);
      return inner(request, context);
    };
  };
  const look = (seat: Seat, lines: string[], team: PokemonSet[], choices: string[]): void => {
    const battle = stream.battle;
    const asked: [Combatant, Combatant][] = [];
    const run = (query: ParsedMechanicsQuery): any => {
      if (query.query.kind !== "damage" || query.query.attacker.set === query.query.defender.set) return probeMechanics({ engine, config: mechanics, snapshot }, query).result;
      asked.push([query.query.attacker, query.query.defender]);
      return { kind: "unsupported", reason: "random_effect" };
    };
    const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines }, sheet ? "open" : "closed");
    const build = sheet ? candidateFeaturesSheetG : candidateFeatures4G;
    totals.requests += 1;
    try {
      // A memo of the game would answer a query of an earlier request without asking it.
      driveSync(build(engine, configs, channel, team, choices.map((choice) => ({ choice, pending: false })), createFeatureMemo()) as never, run);
    } catch (error) {
      if (!(error instanceof FeatureBuildError)) throw error;
      totals.refused += 1; // no rows, so nothing is priced
      return;
    }
    const reader = createInterpreter({ player: seat });
    for (const line of lines) reader.feed(line);
    const state: PublicState = reader.snapshot();
    const seen = new Set<string>();
    for (const pair of asked) {
      for (const [k, side] of (["own", "opponent"] as const).entries()) {
        const one = pair[k] as Combatant;
        const [built] = importPaste(engine, one.set) as [PokemonSet];
        const base = toId(dex.species.get(built.species).baseSpecies);
        const at = Object.entries(state[side].slots).filter(([, index]) => index !== null && toId(dex.species.get((state[side].roster[index] as PublicMon).base_species).baseSpecies) === base);
        if (at.length !== 1) continue; // an Illusion twin: the lines do not say which is which
        const [letter, index] = at[0] as [string, number];
        const pokemon = battle.sides[(seat === "p1") === (side === "own") ? 0 : 1].active[letter.charCodeAt(0) - 97];
        // The row in which ours Mega Evolves is about a Pokemon that does not stand there yet.
        if (one.mega !== (pokemon.species.isMega === true)) continue;
        const mon = state[side].roster[index] as PublicMon;
        const now = change(priced(one), mon);
        const key = `${side}${letter}${now}`;
        if (seen.has(key)) continue;
        seen.add(key);
        totals.compared += 1;
        if (one.ability !== undefined) totals.declared += 1;
        if (one.mega) totals.mega += 1;
        const real = inForce(pokemon);
        if (now === real) continue;
        const cause = side === "own" ? "own" : causeOf(pokemon, battle, lines, seat === "p1" ? "p2" : "p1", mon.name as string, declared || one.ability !== undefined);
        out.push({ where: `${spec.id} ${seat} turn ${battle.turn}`, side, name: mon.name as string, priced: now, real, cause });
      }
    }
  };
  await playRandomBattle(spied, spec, actorFor, format);
  return out;
}

const DIRS = ["illusion", "baton-pass", "baton-pass-volatiles", "fling", "revival", "revival-attacked", "side-guard"];
const single = DIRS.filter((dir) => existsSync(join(GOLDEN_DIR, dir, "battle.json"))).map((dir) => JSON.parse(readFileSync(join(GOLDEN_DIR, dir, "battle.json"), "utf8")) as Spec);
const pendingFirst = (loadRandomCorpus(join(GOLDEN_DIR, "unavailable")) as Spec[]).map((spec) => ({ ...spec, actors: { p1: "pending-first", p2: "pending-first" } }) as Spec);

async function sweep(specs: readonly Spec[], format = GOLDEN_FORMAT, sheet = false): Promise<void> {
  const found: Difference[] = [];
  for (const spec of specs) found.push(...(await replay(spec, format, sheet)));
  for (const { cause } of found) totals.causes[cause] = (totals.causes[cause] ?? 0) + 1;
  const allowed = sheet ? LIMITS.filter((cause) => cause !== "never_shown" && cause !== "holder_unclear") : LIMITS;
  expect(found.filter(({ cause }) => !allowed.includes(cause))).toEqual([]);
}

describe("the ability priced is the one in force, but for the limits the documentation names", () => {
  it("the random games", async () => sweep(loadRandomCorpus() as Spec[]), 600_000);
  it("the games built for one state each, and those with refused choices", async () => sweep([...single, ...pendingFirst]), 600_000);
  it("the games built to reach rare states", async () => sweep(loadRandomCorpus(join(GOLDEN_DIR, "search-fidelity")) as Spec[]), 1_800_000);
  it("the open-sheet games, by the sheet, where nothing is left unshown", async () => sweep(loadOpenSheetCorpus() as Spec[], OPEN_SHEET_FORMAT, true), 600_000);
  it("sees an ability that is not the one in force", async () => {
    const wrong = await replay(loadRandomCorpus()[0] as Spec, GOLDEN_FORMAT, false, (ability, mon) => (mon.own ? "levitate" : ability));
    expect(wrong.filter(({ cause }) => cause === "own").length).toBeGreaterThan(5);
    // An opponent's is declared, so it cannot pass for one that was never shown.
    const foes = await replay(loadRandomCorpus()[0] as Spec, GOLDEN_FORMAT, false, (ability, mon) => (mon.own ? ability : "levitate"), true);
    expect(foes.length).toBeGreaterThan(5);
    expect(foes.filter(({ cause }) => LIMITS.includes(cause))).toEqual([]);
  }, 120_000);
  it("compared many, on every kind of price", () => {
    process.stdout.write(`priced abilities: ${JSON.stringify(totals)}\n`);
    for (const count of [totals.compared, totals.declared, totals.mega, totals.causes.never_shown ?? 0]) expect(count).toBeGreaterThan(100);
  });
});
