import { describe, expect, it } from "vitest";
import { ownChannel, stayFacts } from "../src/index.ts";

const HEAD = [
  "|start",
  "|switch|p1a: Alpha|Alpha, L50|100/100",
  "|switch|p1b: Beta|Beta, L50|100/100",
  "|switch|p2a: Gamma|Gamma, L50|100/100",
  "|switch|p2b: Delta|Delta, L50|100/100",
  "|turn|1",
];
const run = (lines: string[], player: "p1" | "p2" = "p1") => stayFacts({ channel: ownChannel(player, [...HEAD, ...lines]), data: { action_sources: ["move: Round"] } });
const FRESH = { ability: null, starts: {}, same_moves: 0, last_move_hit: null, item_move: null, item_was_off: false, pp_drained: false };

describe("positions", () => {
  it("hold who stands in them, as the viewer sees the sides, and start anew at a switch, a drag and a faint", () => {
    const facts = run(["|move|p2a: Gamma|Tackle|p1a: Alpha", "|switch|p2a: Zeta|Zeta, L50|100/100", "|faint|p1b: Beta", "|drag|p1a: Eta|Eta, L50|100/100"]);
    expect(facts.own).toEqual({ a: { name: "Eta", ...FRESH }, b: null });
    expect(facts.opponent).toEqual({ a: { name: "Zeta", ...FRESH }, b: { name: "Delta", ...FRESH } });
    expect(run([], "p2").own.a?.name).toBe("Gamma");
  });

  it("follow a swap, with an empty position too", () => {
    const facts = run(["|-start|p1a: Alpha|move: Leech Seed", "|faint|p1b: Beta", "|swap|p1a: Alpha|1|[from] move: Ally Switch"]);
    expect(facts.own.a).toBeNull();
    expect(facts.own.b).toMatchObject({ name: "Alpha", starts: { leechseed: {} } });
  });

  it("ignore lines that name no Pokemon in a position", () => {
    const facts = run(["|switch|p1: Alpha|Alpha, L50|100/100", "|faint|p1: Alpha", "|swap|p1: Alpha|1", "|-start|p1: Alpha|Charge", "|-end|p1: Alpha|Charge", "|-item|p1: Alpha|Leek|[from] move: Trick", "|detailschange|p1: Alpha|Alpha-Mega, L50", "|-ability|p1: Alpha|Levitate|[from] ability: Trace", "|move|p1: Alpha|Tackle|p2a: Gamma", "|-activate||move: Splash"]);
    expect(facts.own).toEqual({ a: { name: "Alpha", ...FRESH }, b: { name: "Beta", ...FRESH } });
  });
});

describe("the items a Pokemon was given and lost", () => {
  it("are listed by side and nickname with their turn, on the bench too, and a line that only shows an item is none", () => {
    const facts = run(["|-item|p1a: Alpha|Light Clay|[from] move: Trick", "|-item|p2a: Gamma|Air Balloon", "|-item|p2a: Gamma|Leek|[from] ability: Frisk|[of] p1a: Alpha", "|turn|2", "|-enditem|p1a: Alpha|Light Clay|[from] move: Knock Off|[of] p2a: Gamma", "|-enditem|p1: Alpha|Leek", "|switch|p1a: Eta|Eta, L50|100/100"]);
    expect(facts.item_changes).toEqual({ own: { Alpha: [{ turn: 1, item: "lightclay" }, { turn: 2, item: "" }] }, opponent: {} });
    expect(run(["|-enditem|p1a: Alpha|Leek"], "p2").item_changes).toEqual({ own: {}, opponent: { Alpha: [{ turn: 1, item: "" }] } });
  });

  it("name the one an item was taken from, and both sides of a passed item", () => {
    const moved = (line: string) => { const { own, opponent } = run([line]).item_changes; return [own.Alpha?.at(-1)?.item, own.Beta?.at(-1)?.item, opponent.Gamma?.at(-1)?.item]; };
    for (const from of ["move: Covet", "ability: Magician", "move: Bestow"]) expect(moved(`|-item|p2a: Gamma|Light Clay|[from] ${from}|[of] p1a: Alpha`), from).toEqual(["", undefined, "lightclay"]);
    expect(moved("|-item|p2a: Gamma|Light Clay|[from] ability: Frisk|[of] p1a: Alpha")).toEqual([undefined, undefined, undefined]);
    expect(moved("|-activate|p1a: Alpha|ability: Symbiosis|Heat Rock|[of] p1b: Beta")).toEqual(["", "heatrock", undefined]);
  });

  it("leave out the second line for a berry: one that weakened a hit, or that Cud Chew eats again", () => {
    const weakened = ["|-enditem|p1a: Alpha|Occa Berry|[eat]", "|-activate|p1b: Beta|ability: Symbiosis|Heat Rock|[of] p1a: Alpha", "|-enditem|p1a: Alpha|Occa Berry|[weaken]"];
    expect(run(weakened).item_changes.own.Alpha?.map((change) => change.item)).toEqual(["", "heatrock"]);
    const chew = ["|-item|p1a: Alpha|Light Clay|[from] move: Trick", "|-activate|p1a: Alpha|ability: Cud Chew", "|-enditem|p1a: Alpha|Lum Berry|[eat]"];
    expect(run(chew).item_changes.own.Alpha?.map((change) => change.item)).toEqual(["lightclay"]);
    expect(run([...chew, "|-enditem|p1a: Alpha|Light Clay|[from] move: Knock Off"]).item_changes.own.Alpha?.map((change) => change.item)).toEqual(["lightclay", ""]);
  });

  it("go with whether an effect has kept items from working at any moment of the battle", () => {
    expect(run([]).items_were_off).toBe(false);
    expect(run(["|-fieldstart|move: Magic Room|[of] p1a: Alpha", "|-fieldend|move: Magic Room"]).items_were_off).toBe(true);
    expect(run(["|-start|p1a: Alpha|Embargo", "|switch|p1a: Eta|Eta, L50|100/100"]).items_were_off).toBe(true);
  });
});

describe("the ability an effect gave", () => {
  const ability = (lines: string[]) => { const f = run(lines); return [f.own.a?.ability, f.opponent.a?.ability, f.opponent.b?.ability]; };
  it("is named by Trace and its like, by a swap between opponents and by an ability that replaces the attacker's", () => {
    expect(ability(["|-ability|p1a: Alpha|Intimidate|boost"])).toEqual([null, null, null]);
    expect(ability(["|-ability|p1a: Alpha|Solid Rock|[from] ability: Trace|[of] p2a: Gamma"])).toEqual([{ id: "solidrock" }, null, null]);
    expect(ability(["|-activate|p1a: Alpha|Skill Swap|Levitate|Blaze|[of] p2a: Gamma"])).toEqual([{ id: "levitate" }, { id: "blaze" }, null]);
    expect(ability(["|-activate|p1a: Alpha|ability: Mummy|p2b: Delta|[ability] Blaze"])).toEqual([null, null, { id: "mummy" }]);
  });

  it("is not named after a swap between allies or a Transform", () => {
    expect(ability(["|-activate|p2a: Gamma|Skill Swap|||[of] p2b: Delta"])).toEqual([null, { id: null }, { id: null }]);
    expect(ability(["|-transform|p1a: Alpha|p2a: Gamma"])).toEqual([{ id: null }, null, null]);
  });

  it("is the forme's own after a permanent forme change, and stays through a temporary one", () => {
    const traced = "|-ability|p1a: Alpha|Blaze|[from] ability: Trace|[of] p2a: Gamma";
    expect(ability([traced, "|detailschange|p1a: Alpha|Alpha-Mega, L50"])).toEqual([null, null, null]);
    expect(ability([traced, "|-formechange|p1a: Alpha|Alpha-Rainy"])).toEqual([{ id: "blaze" }, null, null]);
  });
});

describe("what started a volatile", () => {
  const starts = (lines: string[]) => run(lines).own.a?.starts;
  it("is its start line's detail, its effect and the Pokemon that began it with its position", () => {
    expect(starts(["|move|p2b: Delta|Disable|p1a: Alpha", "|-start|p1a: Alpha|Disable|Tackle"])).toEqual({ disable: { detail: "Tackle", origin: null, source: { side: "opponent", name: "Delta", letter: "b" }, hit: false } });
    expect(starts(["|-start|p1a: Alpha|Disable|Tackle|[from] ability: Cursed Body|[of] p2a: Gamma"])).toEqual({ disable: { detail: "Tackle", origin: "ability: Cursed Body", source: { side: "opponent", name: "Gamma", letter: "a" }, hit: false } });
  });

  it("has no source when the log names none, or one that is no longer in play", () => {
    expect(starts(["|-start|p1a: Alpha|Charge"])?.charge?.source).toBeNull();
    expect(starts(["|move|p2b: Delta|Yawn|p1a: Alpha", "|faint|p2b: Delta", "|-start|p1a: Alpha|move: Yawn"])?.yawn?.source).toBeNull();
  });

  it("takes the detail of the latest start and keeps an ability as the origin", () => {
    const protean = "|-start|p1a: Alpha|typechange|Water|[from] ability: Protean";
    expect(starts([protean, "|-start|p1a: Alpha|typechange|Psychic"])?.typechange).toMatchObject({ detail: "Psychic", origin: "ability: Protean" });
    expect(starts(["|-start|p1a: Alpha|typechange|Psychic", protean])?.typechange).toMatchObject({ detail: "Water", origin: "ability: Protean" });
    expect(starts([protean, "|-start|p1a: Alpha|typechange|[from] move: Reflect Type|[of] p2a: Gamma"])?.typechange).toMatchObject({ detail: null });
  });

  it("ends with its end line, and a type change with a forme change", () => {
    expect(starts(["|-start|p1a: Alpha|Charge", "|-end|p1a: Alpha|Charge|[silent]"])).toEqual({});
    for (const line of ["|detailschange|p1a: Alpha|Alpha-Mega, L50", "|-formechange|p1a: Alpha|Alpha-Rainy"]) expect(starts(["|-start|p1a: Alpha|typechange|Water", "|-start|p1a: Alpha|Charge", line])).toHaveProperty("charge");
    expect(starts(["|-start|p1a: Alpha|typechange|Water", "|-formechange|p1a: Alpha|Alpha-Rainy"])).toEqual({});
  });

  it("tells a Substitute that was hit", () => {
    expect(starts(["|-start|p1a: Alpha|Substitute", "|-activate|p1a: Alpha|move: Protect"])?.substitute?.hit).toBe(false);
    expect(starts(["|-start|p1a: Alpha|Substitute", "|-activate|p1a: Alpha|move: Substitute|[damage]"])?.substitute?.hit).toBe(true);
    expect(run(["|-activate|p1a: Alpha|move: Substitute|[damage]"]).own.a?.starts).toEqual({});
  });
});

describe("the run of one move", () => {
  const mon = (lines: string[]) => run(lines).own.a;
  const tackle = "|move|p1a: Alpha|Tackle|p2a: Gamma";
  const hit = "|-damage|p2a: Gamma|50/100";
  it("counts the same move back from the latest, moves another effect made it use included", () => {
    expect(mon([tackle, tackle])?.same_moves).toBe(2);
    expect(mon([tackle, "|move|p1a: Alpha|Growl|p2a: Gamma", tackle])?.same_moves).toBe(1);
    expect(mon([tackle, "|move|p1a: Alpha|Growl|p2a: Gamma|[from] ability: Magic Bounce", tackle])?.same_moves).toBe(1);
    expect(mon([`${tackle}|[from] ability: Dancer`, tackle])?.same_moves).toBe(2);
    expect(mon(["|move|p1a: Alpha|Round|p2a: Gamma|[from] move: Round"])?.same_moves).toBe(1);
  });

  it("tells a hit only when its own lines show damage to another Pokemon and no setback", () => {
    expect(mon([tackle, hit, "|upkeep"])?.last_move_hit).toBe(true);
    expect(mon([tackle, hit])?.last_move_hit).toBeNull();
    expect(mon([tackle, "|upkeep"])?.last_move_hit).toBeNull();
    for (const line of ["|-miss|p1a: Alpha|p2b: Delta", "|-fail|p1a: Alpha", "|-immune|p2b: Delta", "|-activate|p2b: Delta|move: Protect", "|-block|p2b: Delta|ability: Damp"]) expect(mon([tackle, hit, line, "|upkeep"])?.last_move_hit, line).toBeNull();
    expect(mon([`${tackle}|[miss]`, hit, "|upkeep"])?.last_move_hit).toBeNull();
    expect(mon([tackle, "|-damage|p1a: Alpha|90/100", "|upkeep"])?.last_move_hit).toBeNull();
    expect(mon([tackle, "|-damage|p2a: Gamma|90/100|[from] psn", "|upkeep"])?.last_move_hit).toBeNull();
    expect(mon([tackle, hit, "|upkeep", tackle])?.last_move_hit).toBeNull();
    expect(mon([tackle, hit, `${tackle}|[from] move: Instruct`, hit, "|upkeep"])?.last_move_hit).toBeNull();
  });

  it("tells no hit once a turn has passed without a move of its own", () => {
    expect(mon([tackle, hit, "|turn|2"])?.last_move_hit).toBe(true);
    for (const line of ["|cant|p1a: Alpha|flinch", "|-damage|p1a: Alpha|90/100|[from] confusion", "|upkeep"]) expect(mon([tackle, hit, "|turn|2", line, "|turn|3"])?.last_move_hit, line).toBeNull();
  });

  it("tells whether an effect took PP from it", () => {
    expect(mon(["|-activate|p1a: Alpha|move: Spite|Tackle|4"])?.pp_drained).toBe(true);
    expect(mon(["|-activate|p1a: Alpha|Skill Swap|Levitate|Blaze|[of] p2a: Gamma", "|-activate|p1a: Alpha|move: Protect"])?.pp_drained).toBe(false);
  });

  it("tells whether the item was kept from working at any moment of the stay", () => {
    const room = "|-fieldstart|move: Magic Room|[of] p1a: Alpha", end = "|-fieldend|move: Magic Room";
    expect(mon([tackle, "|-fieldstart|move: Trick Room|[of] p1a: Alpha"])?.item_was_off).toBe(false);
    expect(mon([room, end])?.item_was_off).toBe(true);
    expect(mon(["|faint|p1a: Alpha", room, "|switch|p1a: Eta|Eta, L50|100/100", end])?.item_was_off).toBe(true);
    expect(mon([room, end, "|switch|p1a: Eta|Eta, L50|100/100"])?.item_was_off).toBe(false);
    expect(mon(["|-start|p1a: Alpha|Embargo", "|-end|p1a: Alpha|Embargo"])?.item_was_off).toBe(true);
  });

  it("names the first move with the item at work, since the latest change of the item", () => {
    const growl = "|move|p1a: Alpha|Growl|p2a: Gamma";
    expect(mon([tackle, growl])?.item_move).toBe("tackle");
    expect(mon([`${tackle}|[notarget]`])?.item_move).toBe("tackle");
    expect(mon([tackle, "|-item|p1a: Alpha|Choice Scarf|[from] move: Trick"])?.item_move).toBeNull();
    expect(mon([tackle, "|-enditem|p1a: Alpha|Leek|[from] move: Knock Off|[of] p2a: Gamma", growl])?.item_move).toBe("growl");
    expect(mon(["|-fieldstart|move: Magic Room|[of] p1a: Alpha", tackle])?.item_move).toBeNull();
    expect(mon(["|-fieldstart|move: Magic Room|[of] p1a: Alpha", tackle, "|-fieldend|move: Magic Room", growl])?.item_move).toBe("growl");
    expect(mon(["|-fieldstart|move: Trick Room|[of] p1a: Alpha", tackle])?.item_move).toBe("tackle");
    expect(mon(["|-start|p1a: Alpha|Embargo", tackle])?.item_move).toBeNull();
    for (const shown of ["|-item|p1a: Alpha|Air Balloon", "|-item|p1a: Alpha|Leek|[from] ability: Frisk|[of] p2a: Gamma"]) expect(mon([tackle, shown])?.item_move, shown).toBe("tackle");
  });
});
