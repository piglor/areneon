// The ability in force as a damage query declares it (`ability`, beside a set that stays legal), against the engine's own damage in a battle where
// the Pokemon really has it, and how `probe-damage/4` reads it from the player's own channel.
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { interpretChannel, type PublicMon } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { emitted } from "../src/battle-trace.ts";
import { candidateFeatures, type FeatureConfigs, type FeatureRow } from "../src/candidate-features.ts";
import { candidateFeatures4 } from "../src/candidate-features-4.ts";
import { enumerateCandidates } from "../src/choices.ts";
import { queryFacts } from "../src/differential-probe.ts";
import type { PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { MECHANICS_ADAPTER_FORMAT } from "../src/mechanics-result.ts";
import { MechanicsQueryError, mechanicsQueryHash, type ParsedMechanicsQuery, readMechanicsQuery } from "../src/mechanics-query.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import { nativeCase } from "../src/native-probe-backend.ts";
import { playerChannel } from "../src/player-channel.ts";
import { declaresAbility } from "../src/query-history.ts";
import { decodeRequest } from "../src/request.ts";
import { abilityToDeclare, heldFactsNow, shownFoe } from "../src/shown-state.ts";
import { exportPaste } from "../src/teams.ts";
import { config, engine, mechanics, snapshot, vocabulary } from "./damage-aware-support.ts";

const configs = (): FeatureConfigs => ({ vocabulary, config, mechanics, snapshot, data_class: "synthetic" });

const plainSet = (species: string, ability: string, moves: string[], item = ""): PokemonSet =>
  ({ name: "", species, item, ability, moves, nature: "Hardy", gender: "", evs: { ...config.assumed_set.stat_points }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 }) as unknown as PokemonSet;
const FILL = [["Venusaur", "Overgrow"], ["Blastoise", "Torrent"], ["Pikachu", "Static"], ["Gengar", "Cursed Body"]].map(([species, ability]) => plainSet(species as string, ability as string, ["Protect"]));

interface SimPokemon { maxhp: number; ability: string; boosts: Record<string, number>; setAbility(id: string, source: SimPokemon, effect: null, fromForm: boolean): unknown; addVolatile(id: string, source: SimPokemon): unknown; setStatus(id: string, source: SimPokemon, effect: null, ignoreImmunities: boolean): unknown; clearBoosts(): void }
interface Sim {
  log: string[];
  sides: { active: SimPokemon[]; activeRequest: unknown }[];
  randomizer: (damage: number) => number;
  actions: { getDamage(source: SimPokemon, target: SimPokemon, move: unknown, quiet: boolean): number; runMegaEvo(pokemon: SimPokemon): unknown };
  dex: { getActiveMove(move: string): Record<string, unknown> };
  setPlayer(side: string, options: unknown): void;
  makeChoices(...choices: string[]): void;
  singleEvent(...args: unknown[]): unknown;
  runEvent(...args: unknown[]): unknown;
  setActiveMove(move: unknown, source: SimPokemon, target: SimPokemon): void;
}
const start = (own: PokemonSet, foe: PokemonSet, before: (battle: Sim) => void = () => {}): Sim => {
  const battle = new (engine.sim as unknown as { Battle: new (options: unknown) => Sim }).Battle({ formatid: GOLDEN_FORMAT, seed: `sodium,${"04".repeat(16)}` });
  battle.setPlayer("p1", { name: "a", team: [own, ...FILL] });
  battle.setPlayer("p2", { name: "b", team: [foe, ...FILL] });
  before(battle);
  battle.makeChoices("team 1234", "team 1234");
  return battle;
};
type Change = { gained?: string; suppressed?: true; mega?: true; status?: "brn" };
/** The engine's lowest and highest roll, no critical hit, once `ours` and `theirs` happened in a real battle. */
function engineRolls(own: PokemonSet, foe: PokemonSet, move: string, ours: Change, theirs: Change): [number, number] {
  const battle = start(own, foe);
  const [source, target] = battle.sides.map((side) => side.active[0]) as [SimPokemon, SimPokemon];
  for (const [pokemon, other, change] of [[source, target, ours], [target, source, theirs]] as const) {
    if (change.mega) battle.actions.runMegaEvo(pokemon);
    if (change.status !== undefined) pokemon.setStatus(change.status, other, null, true);
    if (change.gained !== undefined) pokemon.setAbility(change.gained, pokemon, null, true);
    if (change.suppressed) pokemon.addVolatile("gastroacid", other);
  }
  // A drop an ability brought is a stage, which a query declares by itself: these queries declare none.
  source.clearBoosts();
  target.clearBoosts();
  return [15, 0].map((roll) => {
    const active = battle.dex.getActiveMove(move);
    active.willCrit = false;
    if (active.target === "allAdjacent" || active.target === "allAdjacentFoes") active.spreadHit = true;
    battle.randomizer = (damage) => Math.trunc(Math.trunc(damage * (100 - roll)) / 100);
    battle.setActiveMove(active, source, target);
    battle.singleEvent("ModifyType", active, null, source, target, active, active);
    battle.runEvent("ModifyType", source, target, active, active);
    battle.runEvent("ModifyMove", source, target, active, active);
    // Levitate is an immunity, which the engine asks before it computes damage.
    const reached = (target as unknown as { runImmunity(type: unknown): boolean }).runImmunity(active);
    return reached ? battle.actions.getDamage(source, target, active, true) : 0;
  }) as [number, number];
}

const NONE = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const side = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
const query = (own: PokemonSet, foe: PokemonSet, move: string, ours: { ability?: string; mega?: boolean; status?: string } = {}, theirs: { ability?: string; mega?: boolean; status?: string } = {}): ParsedMechanicsQuery =>
  readMechanicsQuery({
    schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT,
    query: {
      kind: "damage",
      attacker: { set: exportPaste(engine, [own]), boosts: NONE, status: null, hp: null, mega: false, ...ours },
      defender: { set: exportPaste(engine, [foe]), boosts: NONE, status: null, hp: null, mega: false, ...theirs },
      move, state: { weather: null, terrain: null, trick_room: false, sides: [side, side] },
    },
  });
const ask = (asked: ParsedMechanicsQuery) => probeMechanics({ engine, config: mechanics, snapshot }, asked).result;
const rolls = (asked: ParsedMechanicsQuery): [number, number] => {
  const result = ask(asked);
  if (result.kind !== "computed" || result.answer.kind !== "damage") throw new Error(`no damage: ${JSON.stringify(result)}`);
  const all = result.answer.no_crit as number[];
  return [Math.min(...all), Math.max(...all)];
};

const GARCHOMP = plainSet("Garchomp", "Rough Skin", ["Earthquake", "Dragon Claw", "Protect"]);
const CLEFABLE = plainSet("Clefable", "Magic Guard", ["Protect"]);

describe("a declared ability in force gives the engine's own damage", () => {
  it.each([
    ["the target gained Levitate", GARCHOMP, plainSet("Milotic", "Marvel Scale", ["Protect"]), "earthquake", {}, { gained: "levitate" }],
    ["the target gained Thick Fat", plainSet("Charizard", "Blaze", ["Flamethrower"]), CLEFABLE, "flamethrower", {}, { gained: "thickfat" }],
    ["the target gained Multiscale", GARCHOMP, CLEFABLE, "earthquake", {}, { gained: "multiscale" }],
    ["the attacker gained Huge Power", GARCHOMP, CLEFABLE, "earthquake", { gained: "hugepower" }, {}],
    ["the attacker gained Adaptability", GARCHOMP, CLEFABLE, "earthquake", { gained: "adaptability" }, {}],
    ["the attacker gained Pixilate", plainSet("Snorlax", "Thick Fat", ["Body Slam"]), GARCHOMP, "bodyslam", { gained: "pixilate" }, {}],
    ["the attacker gained Mold Breaker, into Levitate", GARCHOMP, plainSet("Rotom", "Levitate", ["Protect"]), "earthquake", { gained: "moldbreaker" }, {}],
    ["the target's Levitate is suppressed", GARCHOMP, plainSet("Rotom", "Levitate", ["Protect"]), "earthquake", {}, { suppressed: true }],
    ["the target's Thick Fat is suppressed", plainSet("Charizard", "Blaze", ["Flamethrower"]), plainSet("Snorlax", "Thick Fat", ["Protect"]), "flamethrower", {}, { suppressed: true }],
    ["the target's Multiscale is suppressed", plainSet("Charizard", "Blaze", ["Flamethrower"]), plainSet("Dragonite", "Multiscale", ["Protect"]), "flamethrower", {}, { suppressed: true }],
    ["the target's Marvel Scale is suppressed", GARCHOMP, plainSet("Milotic", "Marvel Scale", ["Protect"]), "earthquake", {}, { status: "brn", suppressed: true }],
    ["the attacker's Adaptability is suppressed", plainSet("Basculegion", "Adaptability", ["Wave Crash"]), CLEFABLE, "wavecrash", { suppressed: true }, {}],
    ["the attacker's Huge Power is suppressed", plainSet("Azumarill", "Huge Power", ["Aqua Tail"]), CLEFABLE, "aquatail", { suppressed: true }, {}],
    ["the attacker's Technician is suppressed", plainSet("Scizor", "Technician", ["Bullet Punch"]), CLEFABLE, "bulletpunch", { suppressed: true }, {}],
    ["the attacker's Mold Breaker is suppressed, into Levitate", plainSet("Excadrill", "Mold Breaker", ["Earthquake"]), plainSet("Rotom", "Levitate", ["Protect"]), "earthquake", { suppressed: true }, {}],
    ["a Mega gained Huge Power after it evolved", plainSet("Charizard", "Blaze", ["Dragon Claw"], "Charizardite X"), GARCHOMP, "dragonclaw", { mega: true, gained: "hugepower" }, {}],
  ] as [string, PokemonSet, PokemonSet, string, Change, Change][])("%s", (_name, own, foe, move, ours, theirs) => {
    const declared = ({ gained, suppressed, mega, status }: Change) => ({ ...(mega ? { mega } : {}), ...(status === undefined ? {} : { status }), ...(suppressed ? { ability: "noability" } : gained === undefined ? {} : { ability: gained }) });
    const now = rolls(query(own, foe, move, declared(ours), declared(theirs)));
    expect(now).toEqual(engineRolls(own, foe, move, ours, theirs));
    // Without the declaration the answer is another: the case is one that needs it. (Mega and status aside, which stay declared.)
    expect(rolls(query(own, foe, move, { ...(ours.mega ? { mega: true } : {}) }, { ...(theirs.status === undefined ? {} : { status: theirs.status }) }))).not.toEqual(now);
  });

  it("does nothing on entering: no stage from Intimidate, no weather, no terrain", () => {
    const water = plainSet("Milotic", "Marvel Scale", ["Surf"]);
    const surf = rolls(query(water, GARCHOMP, "surf"));
    // An Intimidate that entered would lower the attack; a Drizzle would strengthen Surf.
    expect(rolls(query(GARCHOMP, plainSet("Milotic", "Marvel Scale", ["Protect"]), "dragonclaw", {}, { ability: "intimidate" }))).toEqual(rolls(query(GARCHOMP, plainSet("Milotic", "Marvel Scale", ["Protect"]), "dragonclaw")));
    expect(rolls(query(water, GARCHOMP, "surf", {}, { ability: "drizzle" }))).toEqual(surf);
    expect(rolls(query(water, GARCHOMP, "surf", { ability: "drizzle" }))).toEqual(surf);
  });

  it("the set is judged as it is, an unknown ability is refused, and a status the ability in force blocks is too", () => {
    const illegal = query({ ...CLEFABLE, ability: "Levitate" } as PokemonSet, GARCHOMP, "moonblast");
    expect(ask(illegal).kind).toBe("refused");
    const rejected = (asked: ParsedMechanicsQuery): string => { try { ask(asked); return "answered"; } catch (error) { return (error as Error).message; } };
    expect(rejected(query(GARCHOMP, CLEFABLE, "earthquake", {}, { ability: "nosuchability" }))).toContain("no ability of that id");
    const paralysed = structuredClone(query(GARCHOMP, CLEFABLE, "earthquake", {}, { ability: "limber" }));
    (paralysed.query as { defender: { status: string } }).defender.status = "par";
    expect(rejected(paralysed)).toContain("does not take that status");
  });
});

describe("the field in the contract and beside the other engines", () => {
  const plain = query(GARCHOMP, CLEFABLE, "earthquake");
  const declared = query(GARCHOMP, CLEFABLE, "earthquake", {}, { ability: "levitate" });

  it("changes a query's hash only where it stands, and no format", () => {
    expect(mechanicsQueryHash(declared)).not.toBe(mechanicsQueryHash(plain));
    expect(JSON.stringify(plain)).not.toContain('"ability"');
    expect(MECHANICS_ADAPTER_FORMAT).toBe(2);
  });

  it("is a damage query's alone", () => {
    const order = { schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query: { kind: "speed_order", sides: [[(plain.query as { attacker: object }).attacker], [{ ...(plain.query as { defender: object }).defender, ability: "levitate" }]], actions: [{ side: 0, position: 0, move: null, mega: false }], state: (plain.query as { state: object }).state } };
    expect(() => readMechanicsQuery(order)).toThrow(MechanicsQueryError);
    expect(() => readMechanicsQuery(order)).toThrow("declared by a damage query only");
  });

  it("goes to the native layer as it stands, and a ledger judges it by the ability in force", () => {
    expect(declaresAbility(declared.query)).toBe(true);
    expect(declaresAbility(plain.query)).toBe(false);
    expect(nativeCase({ engine, config: mechanics, snapshot }, plain)).not.toBeNull();
    expect(nativeCase({ engine, config: mechanics, snapshot }, declared)?.query).toMatchObject({ attacker: expect.not.objectContaining({ ability: expect.anything() }), defender: { ability: "levitate" } });
    const facts = queryFacts(engine);
    expect([plain, declared].map((q) => facts.describe(q).mons[1]?.ability)).toEqual(["magicguard", "levitate"]);
    expect([facts.describe(plain).history, facts.describe(declared).history]).toEqual([false, false]);
  });
});

// ---------------------------------------------------------------- read from the player's own channel

const input = (lines: string[]) => ({
  channel: playerChannel({ schema_version: 1, data_class: "synthetic", player: "p1", lines }),
  candidates: enumerateCandidates(withoutTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length)))).candidates,
});
/** Our channel up to the first move request, `happened` put in before it and the request's own ability changed to `ours`. */
function channelOf(own: PokemonSet, foe: PokemonSet, happened: string[], ours?: string): string[] {
  const seen = (log: string[]): string[] => emitted("update", log.join("\n")).p1.filter((one) => one !== "");
  let [preview, shown] = ["", 0];
  const battle = start(own, foe, (before) => { preview = `|request|${JSON.stringify(before.sides[0]?.activeRequest)}`; shown = before.log.length; });
  const request = structuredClone(battle.sides[0]?.activeRequest) as { side: { pokemon: { ability: string }[] } };
  if (ours !== undefined) (request.side.pokemon[0] as { ability: string }).ability = ours;
  return [...seen(battle.log.slice(0, shown)), preview, ...seen(battle.log.slice(shown)), ...happened, `|request|${JSON.stringify(request)}`];
}
const ppm = (range: [number, number], foe: PokemonSet): [number, number] => {
  const hp = start(GARCHOMP, foe).sides[1]?.active[0]?.maxhp as number;
  return range.map((damage) => Math.min(1_000_000, Math.floor((damage * 1_000_000) / hp))) as [number, number];
};
const firstRow = (rows: readonly FeatureRow[], move = 1): [number, number] => {
  const row = rows.find((one) => one.slot === 0 && one.move === move && one.target === 1 && !one.mega);
  if (row?.kind !== "computed") throw new Error(`no number: ${JSON.stringify(row)}`);
  return [row.min_ppm, row.max_ppm];
};
const four = (lines: string[], own: PokemonSet) => { const { channel, candidates } = input(lines); return candidateFeatures4(engine, configs(), channel, [own, ...FILL], candidates).rows; };
const one = (lines: string[], own: PokemonSet) => { const { channel, candidates } = input(lines); return candidateFeatures(engine, configs(), channel, [own, ...FILL], candidates).rows; };

describe("probe-damage/4 declares the ability in force", () => {
  const MILOTIC = plainSet("Milotic", "Competitive", ["Protect"]);
  // The assumed set takes the species' first listed ability, so the foe of these battles is built with it.
  const first = (vocabulary.roster.find((entry) => entry.id === "milotic") as { abilities: string[] }).abilities[0] as string;
  const foe = { ...MILOTIC, ability: engine.sim.Dex.mod(engine.sim.Dex.formats.get(GOLDEN_FORMAT).mod).abilities.get(first).name } as PokemonSet;
  const GAINED = "|-ability|p2a: Milotic|Levitate|[from] move: Skill Swap|[of] p2b: Venusaur";

  it("an opponent that gained one: as the engine, and its own again once it has left the field and come back", () => {
    const own = GARCHOMP;
    expect(firstRow(four(channelOf(own, foe, [GAINED]), own))).toEqual(ppm(engineRolls(own, foe, "earthquake", {}, { gained: "levitate" }), foe));
    const back = channelOf(own, foe, [GAINED, "|switch|p2a: Blastoise|Blastoise, L50, M|100/100", "|switch|p2a: Milotic|Milotic, L50, F|100/100"]);
    expect(firstRow(four(back, own))).toEqual(ppm(engineRolls(own, foe, "earthquake", {}, {}), foe));
    expect(firstRow(four(back, own))).toEqual(firstRow(one(channelOf(own, foe, []), own)));
  });

  it.each([
    ["showed its ability", "|-ability|p2a: Manectric|Lightning Rod|boost"],
    ["showed its ability by an immunity", "|-immune|p2a: Manectric|[from] ability: Lightning Rod"],
    ["gained one", "|-ability|p2a: Manectric|Volt Absorb|[from] move: Skill Swap|[of] p2b: Venusaur"],
  ])("an opponent that %s and then Mega Evolved has its Mega form's", (_name, before) => {
    const raichu = plainSet("Raichu", "Static", ["Thunderbolt", "Protect"]);
    const manectric = plainSet("Manectric", "Lightning Rod", ["Protect"], "Manectite");
    const evolved = ["|detailschange|p2a: Manectric|Manectric-Mega, L50, M", "|-mega|p2a: Manectric|Manectric|Manectite"];
    const real = ppm(engineRolls(raichu, manectric, "thunderbolt", {}, { mega: true }), manectric);
    expect(real[0]).toBeGreaterThan(0);
    expect(firstRow(four(channelOf(raichu, manectric, [before, ...evolved]), raichu))).toEqual(real);
    // What it gains after it evolved counts again.
    const after = channelOf(raichu, manectric, [before, ...evolved, "|-ability|p2a: Manectric|Volt Absorb|[from] ability: Trace|[of] p1a: Raichu"]);
    expect(firstRow(four(after, raichu))).toEqual([0, 0]);
  });

  it("our own, as the request states it, and not in the row in which it Mega Evolves", () => {
    const own = plainSet("Charizard", "Blaze", ["Dragon Claw", "Protect"], "Charizardite X");
    const lines = channelOf(own, foe, ["|-ability|p1a: Charizard|Huge Power|[from] move: Skill Swap|[of] p2a: Milotic"], "hugepower");
    const rows = four(lines, own);
    expect(firstRow(rows)).toEqual(ppm(engineRolls(own, foe, "dragonclaw", { gained: "hugepower" }, {}), foe));
    const mega = (list: readonly FeatureRow[]) => list.filter((row) => row.slot === 0 && row.mega);
    expect(mega(rows).length).toBeGreaterThan(0);
    expect(mega(rows)).toEqual(mega(one(channelOf(own, foe, []), own)));
  });

  it("a suppressed one on either side is no ability", () => {
    const rotom = plainSet("Rotom", "Levitate", ["Protect"]);
    expect(firstRow(four(channelOf(GARCHOMP, rotom, ["|-endability|p2a: Rotom"]), GARCHOMP))).toEqual(ppm(engineRolls(GARCHOMP, rotom, "earthquake", {}, { suppressed: true }), rotom));
    const azumarill = plainSet("Azumarill", "Huge Power", ["Aqua Tail", "Protect"]);
    expect(firstRow(four(channelOf(azumarill, foe, ["|-endability|p1a: Azumarill"]), azumarill))).toEqual(ppm(engineRolls(azumarill, foe, "aquatail", { suppressed: true }, {}), foe));
  });
});

describe("what the channel shows of an opponent's Pokemon", () => {
  const OPEN = ["|gametype|doubles", "|player|p1|A|", "|player|p2|B|", "|clearpoke", "|poke|p2|Milotic, L50, F|", "|switch|p2a: Milotic|Milotic, L50, F|100/100"];
  const gained = "|-ability|p2a: Milotic|Levitate|[from] ability: Trace|[of] p1a: Rotom";
  const back = "|switch|p2a: Milotic|Milotic, L50, F|100/100";
  const mega = ["|detailschange|p2a: Milotic|Milotic-Mega, L50, F", "|-mega|p2a: Milotic|Milotic|Miloticite"];
  const foe = (...lines: string[]) => {
    const all = [...OPEN, ...lines];
    const mon = interpretChannel("p1", all).frames.at(-1)?.state.opponent.roster[0] as PublicMon;
    return shownFoe(heldFactsNow(engine, GOLDEN_FORMAT, "p1", all), mon);
  };

  it("a gained ability holds until it enters again or Mega Evolves, and is never its own", () => {
    expect(foe(gained)).toMatchObject({ inForce: "levitate", own: null });
    expect(foe(gained, back)).toMatchObject({ inForce: null, own: null });
    expect(foe(gained, ...mega)).toMatchObject({ inForce: null, own: null });
    // What a Mega Evolved Pokemon gained counts again.
    expect(foe(...mega, "|-ability|p2a: Milotic|Drizzle|[from] ability: Trace|[of] p1a: Pelipper").inForce).toBe("drizzle");
  });

  it("one shown before it Mega Evolved is not in force after it", () => {
    expect(foe("|-ability|p2a: Milotic|Competitive|boost", ...mega)).toMatchObject({ inForce: null, own: "competitive" });
  });

  it("its own is in force again once it enters, also when the line that replaced it named it", () => {
    const seed = "|-ability|p2a: Milotic|Insomnia|Competitive|[from] move: Worry Seed";
    expect(foe(seed)).toMatchObject({ inForce: "insomnia", own: "competitive" });
    expect(foe(seed, back)).toMatchObject({ inForce: "competitive", own: "competitive" });
  });

  it("an eaten berry is not held again because its effect is shown after it", () => {
    const eaten = ["|-damage|p2a: Milotic|40/100", "|-enditem|p2a: Milotic|Sitrus Berry|[eat]", "|-heal|p2a: Milotic|65/100|[from] item: Sitrus Berry"];
    expect(foe(...eaten).mon).toMatchObject({ item: null, item_known: true, item_lost: true });
  });

  it("nothing is known of a Pokemon no line has named", () => {
    const mon = interpretChannel("p1", ["|poke|p2|Milotic, L50, F|"]).frames.at(-1)?.state.opponent.roster[0] as PublicMon;
    expect(shownFoe([], mon)).toEqual({ mon, inForce: null, own: null });
  });

  it("is declared only where the set does not give it", () => {
    expect(abilityToDeclare("blaze", "blaze", false)).toBeUndefined();
    expect(abilityToDeclare("blaze", null, false)).toBeUndefined();
    expect(abilityToDeclare("blaze", "levitate", false)).toBe("levitate");
    expect(abilityToDeclare("blaze", "levitate", true)).toBe("noability");
  });
});
