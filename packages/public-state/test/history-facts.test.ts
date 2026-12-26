import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  HISTORY_FACTS_FORMAT,
  HISTORY_FACTS_PATH,
  HistoryFactsError,
  HistoryFactsReader,
  type HistoryFacts,
  type HistoryFactsData,
  type PokemonHistory,
  UNSETTLED,
  historyFacts,
  historyFactsAtRequests,
  historyFactsSha256,
  ownHistoryChannel,
  readerSha256,
  worldFactsSha256,
} from "../src/index.ts";

// Hand-written lines for every history fact, reset and refusal (ADR-022 erratum E-22.5.2). The data is invented
// to the shape the bridge reads from the pinned engine; the live-engine parity test holds the facts equal to the
// engine's own fields on every committed battle.

const data: HistoryFactsData = {
  stall_moves: ["protect", "detect", "quickguard", "wideguard"],
  ally_side_moves: ["quickguard", "wideguard"],
  stall_counter: { start: 3, factor: 3, max: 27 },
  action_sources: ["move: Round", "ability: Dancer"],
  external_action_sources: ["ability: Dancer"],
  item_use_sources: ["move: Fling"],
  eat_tags: ["eat", "weaken"],
  steal_eat_tags: ["stealeat"],
  gem_tags: ["gem"],
  eaten_berries: ["oranberry"],
  last_item_restorers: ["move: Recycle"],
  last_item_takers: ["ability: Pickup"],
  direct_end_items: ["airballoon"],
  null_cant_reasons: ["recharge"],
  protect_breaker_moves: ["feint"],
  slot_conditions: [
    { id: "futuremove", moves: ["futuresight"], residual_turns: 3 },
    { id: "wish", moves: ["wish"], residual_turns: 2 },
  ],
  volatile_not_copied: ["torment"],
  shed_tail_copies: ["substitute"],
  smart_target_moves: ["dragondarts"],
  multiaccuracy_moves: [{ move: "populationbomb", hits: 10 }],
  protocol_starts: ["fallen", "typeadd", "typechange"],
  volatile_overwrites: [{ move: "psychup", volatiles: ["dragoncheer", "focusenergy"] }],
  field_removals: [{ id: "gravity", volatiles: ["magnetrise", "telekinesis"] }],
};

const HEAD = [
  "|player|p1|Ann|1|",
  "|player|p2|Bob|2|",
  "|start",
  "|switch|p1a: Alpha|Alpha, L50|100/100",
  "|switch|p1b: Beta|Beta, L50|100/100",
  "|switch|p2a: Gamma|Gamma, L50|100/100",
  "|switch|p2b: Delta|Delta, L50|100/100",
];
const request = (moves: { id: string; maxpp?: number }[], second = moves): string =>
  `|request|${JSON.stringify({ active: [{ moves }, { moves: second }], side: { pokemon: [] } })}`;
const REQUEST = request([{ id: "tackle", maxpp: 10 }, { id: "protect", maxpp: 10 }, { id: "struggle" }]);
const TURN = (n: number): string[] => ["|", `|turn|${n}`];
const END = ["|", "|upkeep"];

const run = (lines: string[], player: "p1" | "p2" = "p1"): HistoryFacts => historyFacts({ channel: ownHistoryChannel(player, lines), data });
const mon = (facts: HistoryFacts, side: "own" | "opponent", letter: string): Extract<PokemonHistory, { unknown: false }> => {
  const found = facts[side].active[letter];
  if (found === null || found === undefined || found.unknown) throw new Error("no known Pokemon");
  return found;
};
const code = (fn: () => unknown): string => {
  try {
    fn();
  } catch (error) {
    expect(error).toBeInstanceOf(HistoryFactsError);
    return (error as HistoryFactsError).code;
  }
  return "none";
};

describe("identity and input", () => {
  it("has a format id and a file hash of its own, and leaves the reader's and the world facts' bytes alone", () => {
    expect(HISTORY_FACTS_FORMAT).toBe("history-facts/7");
    expect(historyFactsSha256()).toBe(createHash("sha256").update(readFileSync(HISTORY_FACTS_PATH)).digest("hex"));
    expect(historyFactsSha256()).not.toBe(readerSha256());
    expect(historyFactsSha256()).not.toBe(worldFactsSha256());
  });

  it("imports nothing and names no game move, item or ability (only protocol tokens)", () => {
    const source = readFileSync(HISTORY_FACTS_PATH, "utf8");
    expect(source).not.toMatch(/^\s*import\s/m);
    expect(source).not.toMatch(/require\(/);
    const code = source.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
    const literals = [...code.matchAll(/"([^"\n]*)"|`([^`\n]*)`/g)].map((m) => (m[1] ?? m[2] ?? "").toLowerCase());
    // Every string literal of the module must be a protocol wire token, an error code or a structural word listed here. A new
    // literal (a game id such as a move, item or ability, or a `[from]` text) fails until a reviewer adds it on purpose; game
    // facts come from `HistoryFactsData`. `stall` is the engine's condition id of the Baton Pass / Shed Tail copy table,
    // `recoil` and `confusion` are the `[from]` wire tokens of the engine's own damage sources, `slot` a wire word, `}` a fragment of the error-message template.
    const accepted = new Set([
      "history-facts/7", "ability: ", "weaken", "p1", "p2", "bad_player", "secret_marker", "malformed_line", "unattributable_line", "stall_unresolved",
      "historyfactserror", "|", "|split", "|split|", "unsettled", "ok", "failed",
      "unknown", "none", "", "request", "move", "cant", "switch", "drag", "faint", "turn", "upkeep", "replace", "swap", "win", "tie",
      "-damage", "-heal", "-boost", "-unboost", "-status", "-start", "-sidestart", "-fieldstart", "-weather", "-singleturn",
      "-singlemove", "-curestatus", "-setboost", "-item", "-ability", "-clearallboost", "-clearboost", "-clearnegativeboost",
      "-clearpositiveboost", "-copyboost", "-swapboost", "-invertboost", "-cureteam", "-sethp", "-transform", "-formechange",
      "-prepare", "-mustrecharge", "-sideend", "-fieldend", "-end", "-enditem", "pending_slot", "?", "-fail", "-notarget", "-miss",
      "-immune", "-activate", "from", "string", "number", "baton pass", "shed tail", "slot", "of", "move: ", "|request|",
      "stall", "recoil", "confusion", "damage", "-hitcount", "}",
      // the five stat ids a volatile id can end in (`protosynthesisatk`): protocol wire tokens, as in a `-boost` line
      "atk", "def", "spa", "spd", "spe",
    ]);
    const unexpected = literals.filter((l) => !accepted.has(l) && !l.includes("${"));
    expect(unexpected).toEqual([]);
    for (const id of ["protect", "fling", "recycle", "pickup", "harvest", "wish", "futuresight", "feint", "quickguard", "wideguard", "dancer", "round", "berry", "tackle", "gem", "stealeat"]) {
      expect(literals.filter((l) => l.includes(id)), id).toEqual([]);
    }
    // the only move names are the wire's `[from]` texts of the two copying switches
    expect(literals).toContain("baton pass");
  });

  it("takes only the branded own channel", () => {
    const channel = ownHistoryChannel("p1", HEAD);
    expect(channel.player).toBe("p1");
    expect(() =>
      historyFacts({
        // @ts-expect-error: the omniscient log is not an OwnHistoryChannel
        channel: { player: "p1", lines: HEAD },
        data,
      }),
    ).not.toThrow();
    // @ts-expect-error: a team may not be passed
    historyFacts({ channel, data, team: [] });
    // @ts-expect-error: a seed may not be passed
    historyFacts({ channel, data, seed: "x" });
  });

  it("refuses a bad player, a line that is no protocol line and a split marker", () => {
    expect(code(() => ownHistoryChannel("p3", HEAD))).toBe("bad_player");
    expect(code(() => ownHistoryChannel("p1", ["move"]))).toBe("malformed_line");
    expect(code(() => ownHistoryChannel("p1", ["|split|p1"]))).toBe("secret_marker");
    expect(code(() => ownHistoryChannel("p1", ["|split"]))).toBe("secret_marker");
  });
});

describe("move actions", () => {
  it("counts own move lines, cant lines and the confusion self-hit, not called moves", () => {
    const facts = run([
      ...HEAD,
      ...TURN(1),
      "|move|p1a: Alpha|Tackle|p2a: Gamma",
      "|-damage|p2a: Gamma|80/100",
      "|move|p1b: Beta|Metronome|p1b: Beta",
      "|move|p1b: Beta|Tackle|p2a: Gamma|[from] move: Metronome",
      "|cant|p2a: Gamma|par",
      "|-activate|p2b: Delta|confusion",
      "|-damage|p2b: Delta|90/100|[from] confusion",
      ...END,
    ]);
    expect(mon(facts, "own", "a").move_actions).toBe(1);
    expect(mon(facts, "own", "b").move_actions).toBe(1);
    expect(mon(facts, "opponent", "a").move_actions).toBe(1);
    expect(mon(facts, "opponent", "b").move_actions).toBe(1);
  });

  it("counts an action of its own that another effect names (a listed source), and a sleep-usable move after a cant once", () => {
    const facts = run([
      ...HEAD,
      ...TURN(1),
      "|move|p1a: Alpha|Tackle|p2a: Gamma",
      "|move|p1b: Beta|Round|p2a: Gamma|[from] move: Round",
      "|cant|p2b: Delta|slp",
      "|move|p2b: Delta|Snore|p1a: Alpha",
      ...END,
    ]);
    expect(mon(facts, "own", "b").move_actions).toBe(1);
    expect(mon(facts, "opponent", "b").move_actions).toBe(1);
  });

  it("counts a sleeping Pokemon's move once when lines of effect come between its cant and the move (a forme change, a confusion that ends)", () => {
    for (const between of [["|-formechange|p2b: Delta|Delta-Blade|"], ["|-end|p2b: Delta|confusion"], []]) {
      const facts = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Tackle|p2a: Gamma", "|cant|p2b: Delta|slp", ...between, "|move|p2b: Delta|Snore|p1a: Alpha", ...END]);
      expect(mon(facts, "opponent", "b").move_actions).toBe(1);
    }
    // another action in between is another action: the cant and a later move of the same Pokemon are two
    const two = run([...HEAD, ...TURN(1), "|cant|p2b: Delta|slp", "|move|p2a: Gamma|Tackle|p1a: Alpha", "|move|p2b: Delta|Snore|p1a: Alpha", ...END]);
    expect(mon(two, "opponent", "b").move_actions).toBe(2);
  });

  it("resets at a switch-in", () => {
    const facts = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Tackle|p2a: Gamma", ...END, ...TURN(2), "|switch|p1a: Alpha|Alpha, L50|90/100"]);
    expect(mon(facts, "own", "a").move_actions).toBe(0);
  });
});

describe("the stall counter", () => {
  const protect = (n: number, user = "p1a: Alpha"): string[] => [...TURN(n), `|move|${user}|Protect|${user}`, `|-singleturn|${user}|Protect`, ...END];

  it("follows consecutive successful uses to the ceiling and ends with the turn after", () => {
    expect(mon(run([...HEAD, ...protect(1)]), "own", "a").stall_counter).toBe(3); // after the residual of its own turn the volatile has one turn left
    const first = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Protect|p1a: Alpha", "|-singleturn|p1a: Alpha|Protect"]);
    expect(mon(first, "own", "a").stall_counter).toBe(3);
    const second = run([...HEAD, ...protect(1), ...TURN(2), "|move|p1a: Alpha|Protect|p1a: Alpha", "|-singleturn|p1a: Alpha|Protect"]);
    expect(mon(second, "own", "a").stall_counter).toBe(9);
    const next = run([...HEAD, ...protect(1), ...TURN(2)]);
    expect(mon(next, "own", "a").stall_counter).toBe(3); // the volatile lasts through the turn after a use
    const gone = run([...HEAD, ...protect(1), ...TURN(2), ...END, ...TURN(3)]);
    expect(mon(gone, "own", "a").stall_counter).toBeNull();
    const capped = run([...HEAD, ...protect(1), ...protect(2), ...protect(3), ...protect(4), ...TURN(5), "|move|p1a: Alpha|Protect|p1a: Alpha", "|-singleturn|p1a: Alpha|Protect"]);
    expect(mon(capped, "own", "a").stall_counter).toBe(27);
  });

  it("a failed use ends the chain, a called one counts, and a breaker deletes the volatile", () => {
    const failed = run([...HEAD, ...protect(1), ...TURN(2), "|move|p1a: Alpha|Protect|p1a: Alpha", "|-fail|p1a: Alpha"]);
    expect(mon(failed, "own", "a").stall_counter).toBeNull();
    const called = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Metronome|p1a: Alpha", "|move|p1a: Alpha|Protect|p1a: Alpha|[from] move: Metronome", "|-singleturn|p1a: Alpha|Protect"]);
    expect(mon(called, "own", "a").stall_counter).toBe(3);
    const calledAlone = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Protect|p1a: Alpha|[from] move: Metronome", "|-singleturn|p1a: Alpha|Protect"]);
    expect(mon(calledAlone, "own", "a").stall_counter).toBe(3);
    const broken = run([...HEAD, ...protect(1), ...TURN(2), "|move|p2a: Gamma|Feint|p1a: Alpha", "|-activate|p1a: Alpha|move: Feint"]);
    expect(mon(broken, "own", "a").stall_counter).toBeNull();
    const other = run([...HEAD, ...protect(1), ...TURN(2), "|move|p2a: Gamma|Tackle|p1a: Alpha", "|-activate|p1a: Alpha|move: Tackle", "|-activate|p1b: Beta|ability: Static"]);
    expect(mon(other, "own", "a").stall_counter).toBe(3);
  });

  it("an instructed stall move prints nothing and counts as one more use (#1378; the engine triples the counter again)", () => {
    const lines = [...HEAD, ...TURN(1), "|move|p1a: Alpha|Protect|p1a: Alpha", "|-singleturn|p1a: Alpha|Protect", "|move|p2a: Gamma|Instruct|p1a: Alpha", "|-singleturn|p1a: Alpha|move: Instruct|[of] p2a: Gamma", "|move|p1a: Alpha|Protect|p1a: Alpha", "|move|p2b: Delta|Tackle|p1b: Beta", ...END];
    expect(mon(run(lines), "own", "a").stall_counter).toBe(9);
    // a stalling use that did not succeed this turn and prints nothing is still unresolved
    expect(code(() => run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Protect|p1a: Alpha", "|move|p2b: Delta|Tackle|p1b: Beta", ...END]))).toBe("stall_unresolved");
  });

  it("a side-condition stall move whose condition is already up prints nothing and still succeeds", () => {
    const facts = run([
      ...HEAD,
      ...TURN(1),
      "|move|p1a: Alpha|Wide Guard|p1a: Alpha",
      "|-singleturn|p1a: Alpha|Wide Guard",
      "|move|p1b: Beta|Wide Guard|p1b: Beta",
      "|move|p2a: Gamma|Tackle|p1a: Alpha",
    ]);
    expect(mon(facts, "own", "b").stall_counter).toBe(3);
  });

  it("a stalling move with no outcome line is a typed refusal, and the facts before it stand", () => {
    const lines = [...HEAD, ...TURN(1), "|move|p1a: Alpha|Protect|p1a: Alpha", "|move|p2a: Gamma|Tackle|p1a: Alpha"];
    expect(code(() => run(lines))).toBe("stall_unresolved");
    expect(code(() => run(lines.slice(0, -1)))).toBe("stall_unresolved");
    const points = historyFactsAtRequests({ channel: ownHistoryChannel("p1", [...HEAD, REQUEST, ...lines.slice(HEAD.length), REQUEST]), data });
    expect(points.map((p) => p.refusal)).toEqual([null, "stall_unresolved"]);
    expect(points[0]?.facts?.turn).toBe(0);
  });

  it("a Baton Pass hands the counter over (the copy table decides), a Shed Tail does not", () => {
    const passed = run([...HEAD, ...protect(1), ...TURN(2), "|switch|p1a: Alpha|Alpha, L50|100/100|[from] Baton Pass"]);
    expect(mon(passed, "own", "a").stall_counter).toBe(3);
    const shed = run([...HEAD, ...protect(1), ...TURN(2), "|switch|p1a: Alpha|Alpha, L50|100/100|[from] Shed Tail"]);
    expect(mon(shed, "own", "a").stall_counter).toBeNull();
    const refused = run([...HEAD, ...protect(1), ...TURN(2), "|switch|p1a: Alpha|Alpha, L50|100/100"]);
    expect(mon(refused, "own", "a").stall_counter).toBeNull();
    const noCopy = historyFacts({ channel: ownHistoryChannel("p1", [...HEAD, ...protect(1), ...TURN(2), "|switch|p1a: Alpha|Alpha, L50|100/100|[from] Baton Pass"]), data: { ...data, volatile_not_copied: ["stall"], shed_tail_copies: ["stall"] } });
    expect(mon(noCopy, "own", "a").stall_counter).toBeNull();
    const shedCopies = historyFacts({ channel: ownHistoryChannel("p1", [...HEAD, ...protect(1), ...TURN(2), "|switch|p1a: Alpha|Alpha, L50|100/100|[from] Shed Tail"]), data: { ...data, shed_tail_copies: ["stall"] } });
    expect(mon(shedCopies, "own", "a").stall_counter).toBe(3);
  });
});

describe("hits, hurt and attackers", () => {
  const hit = (target = "p2a: Gamma"): string[] => [`|move|p1a: Alpha|Tackle|${target}`, `|-damage|${target}|70/100`];

  it("counts one hit per damage line of a move, notes the attacker and the hurt, and resets by the turn", () => {
    const facts = run([
      ...HEAD,
      ...TURN(1),
      "|move|p1a: Alpha|Double Hit|p2a: Gamma",
      "|-damage|p2a: Gamma|80/100",
      "|-damage|p2a: Gamma|60/100",
      "|-hitcount|p2a: Gamma|2",
      "|move|p1b: Beta|Tackle|p2a: Gamma",
      "|-damage|p2a: Gamma|50/100",
    ]);
    const gamma = mon(facts, "opponent", "a");
    expect(gamma.times_attacked).toBe(3);
    expect(gamma.hurt_this_turn).toBe(true);
    expect(gamma.attackers_this_turn).toEqual(["own:a", "own:b"]);
    const later = run([...HEAD, ...TURN(1), ...hit(), ...END, ...TURN(2)]);
    expect(mon(later, "opponent", "a").times_attacked).toBe(1);
    expect(mon(later, "opponent", "a").hurt_this_turn).toBe(false);
    expect(mon(later, "opponent", "a").attackers_this_turn).toEqual([]);
  });

  it("keeps hurt through turn 1 but not through a later turn, and resets everything at a switch", () => {
    const early = run([...HEAD, "|move|p1a: Alpha|Tackle|p2a: Gamma", "|-damage|p2a: Gamma|70/100", ...TURN(1)]);
    expect(mon(early, "opponent", "a").hurt_this_turn).toBe(true);
    expect(mon(early, "opponent", "a").attackers_this_turn).toEqual([]);
    const out = run([...HEAD, ...TURN(1), ...hit(), ...END, ...TURN(2), "|switch|p2a: Gamma|Gamma, L50|70/100"]);
    expect(mon(out, "opponent", "a").times_attacked).toBe(0);
  });

  it("a Substitute's damage and a user's own cost are no hit and no hurt; confusion and a drain are hurt; recoil is direct", () => {
    const facts = run([
      ...HEAD,
      ...TURN(1),
      "|move|p1a: Alpha|Substitute|p1a: Alpha",
      "|-start|p1a: Alpha|Substitute",
      "|-damage|p1a: Alpha|75/100",
      "|move|p2a: Gamma|Tackle|p1a: Alpha",
      "|-activate|p1a: Alpha|move: Substitute|[damage]",
      "|move|p2b: Delta|Struggle|p1b: Beta",
      "|-damage|p1b: Beta|90/100",
      "|-damage|p2b: Delta|90/100|[from] recoil",
      "|-activate|p1b: Beta|confusion",
      "|-damage|p1b: Beta|80/100|[from] confusion",
    ]);
    const alpha = mon(facts, "own", "a");
    expect(alpha.times_attacked).toBe(0);
    expect(alpha.hurt_this_turn).toBe(false);
    expect(mon(facts, "opponent", "b").hurt_this_turn).toBe(false);
    expect(mon(facts, "own", "b").times_attacked).toBe(1);
    expect(mon(facts, "own", "b").hurt_this_turn).toBe(true);
    expect(mon(facts, "own", "b").move_actions).toBe(1);
  });

  describe("the hits a Substitute takes (the engine adds a move's hits once, when its last hit dealt number damage)", () => {
    const foe = "p2a: Gamma";
    const attacked = (action: string[]): number => mon(run([...HEAD, ...TURN(1), `|move|p1a: Alpha|Double Hit|${foe}`, ...action, ...END, ...TURN(2)]), "opponent", "a").times_attacked;
    const absorbed = `|-activate|${foe}|move: Substitute|[damage]`;
    const broken = `|-end|${foe}|Substitute`;
    const dealt = `|-damage|${foe}|60/100`;

    it("counts the hit that broke a Substitute when the last hit dealt damage", () => {
      expect(attacked([broken, dealt, `|-hitcount|${foe}|2`])).toBe(2);
      expect(attacked([absorbed, dealt, `|-hitcount|${foe}|2`])).toBe(2);
    });
    it("counts none when the last hit was a Substitute's, whatever the earlier hits dealt", () => {
      expect(attacked([dealt, absorbed, `|-hitcount|${foe}|2`])).toBe(0);
      expect(attacked([absorbed, broken])).toBe(0);
      expect(attacked([absorbed])).toBe(0);
    });
    it("is unchanged for plain hits, and a Substitute's own cost or a move [from] tag is no hit", () => {
      expect(attacked([dealt, dealt, `|-hitcount|${foe}|2`])).toBe(2);
      expect(attacked([`|-end|${foe}|Substitute|[from] move: Tidy Up`])).toBe(0);
    });
    it("counts a hit a Substitute took as an effect on a target: the move did not fail", () => {
      const result = (action: string[]): boolean | null => mon(run([...HEAD, ...TURN(1), `|move|p1a: Alpha|Earthquake|${foe}|[spread] p1b`, ...action, ...END, ...TURN(2)]), "own", "a").last_move_failed;
      expect(result([`|-immune|p2b: Delta`, absorbed])).toBe(false);
      expect(result([`|-immune|p2b: Delta`, `|-immune|${foe}`])).toBe(true);
    });
  });

  describe("the moves whose Substitute hits count (the engine's smartTarget and multiaccuracy flags)", () => {
    const foeA = "p2a: Gamma";
    const foeB = "p2b: Delta";
    const absorbed = (who: string): string => `|-activate|${who}|move: Substitute|[damage]`;
    const dealt = (who: string): string => `|-damage|${who}|60/100`;
    const counts = (move: string, action: string[], who: string): number =>
      mon(run([...HEAD, ...TURN(1), `|move|p1a: Alpha|${move}|${foeA}`, ...action, ...END, ...TURN(2)]), "opponent", who === foeA ? "a" : "b").times_attacked;

    it("a smart-target move that hit two Pokemon counts one hit on each, a Substitute's too", () => {
      const both = (first: string, second: string): string[] => [first, `|-anim|p1a: Alpha|Dragon Darts|${foeB}`, second];
      expect(counts("Dragon Darts", both(dealt(foeA), absorbed(foeB)), foeA)).toBe(1);
      expect(counts("Dragon Darts", both(dealt(foeA), absorbed(foeB)), foeB)).toBe(1);
      expect(counts("Dragon Darts", both(absorbed(foeA), absorbed(foeB)), foeA)).toBe(1);
      expect(counts("Dragon Darts", both(absorbed(foeA), absorbed(foeB)), foeB)).toBe(1);
      expect(counts("Dragon Darts", both(absorbed(foeA), `|-end|${foeB}|Substitute`), foeB)).toBe(1);
    });
    it("the attackers this turn follow the hits that count: a Substitute's hit of a smart-target move, or of a move that ended at a failed check, names the user", () => {
      const attackers = (move: string, action: string[], who: string): string[] | null =>
        mon(run([...HEAD, ...TURN(1), `|move|p1a: Alpha|${move}|${foeA}`, ...action]), "opponent", who === foeA ? "a" : "b").attackers_this_turn;
      const both = [absorbed(foeA), `|-anim|p1a: Alpha|Dragon Darts|${foeB}`, absorbed(foeB)];
      expect(attackers("Dragon Darts", both, foeA)).toEqual(["own:a"]);
      expect(attackers("Dragon Darts", both, foeB)).toEqual(["own:a"]);
      expect(attackers("Dragon Darts", [absorbed(foeA), absorbed(foeA)], foeA)).toEqual([]);
      expect(attackers("Double Hit", [dealt(foeA), absorbed(foeB)], foeB)).toEqual([]);
      expect(attackers("Population Bomb", [absorbed(foeA), absorbed(foeA), `|-hitcount|${foeA}|2`], foeA)).toEqual(["own:a"]);
      expect(attackers("Population Bomb", [absorbed(foeA), `|-hitcount|${foeB}|1`], foeA)).toEqual([]);
    });
    it("a smart-target move that hit one Pokemon twice counts a Substitute's hits as any move's, and a move not marked counts none", () => {
      expect(counts("Dragon Darts", [absorbed(foeA), absorbed(foeA)], foeA)).toBe(0);
      expect(counts("Dragon Darts", [dealt(foeA), absorbed(foeA)], foeA)).toBe(0);
      expect(counts("Double Hit", [dealt(foeA), absorbed(foeB)], foeA)).toBe(1);
      expect(counts("Double Hit", [dealt(foeA), absorbed(foeB)], foeB)).toBe(0);
    });
    it("a multiaccuracy move that ended at a failed check counts the hits it made, the last one a Substitute's too", () => {
      const run3 = [absorbed(foeA), absorbed(foeA), absorbed(foeA)];
      expect(counts("Population Bomb", [...run3, `|-hitcount|${foeA}|3`], foeA)).toBe(3);
      expect(counts("Population Bomb", [absorbed(foeA), absorbed(foeA), `|-end|${foeA}|Substitute`, `|-hitcount|${foeA}|3`], foeA)).toBe(3);
    });
    it("a multiaccuracy move that ran to its last hit counts none when that hit was a Substitute's, and every hit when it dealt damage", () => {
      const all = Array.from({ length: 10 }, () => absorbed(foeA));
      expect(counts("Population Bomb", [...all, `|-hitcount|${foeA}|10`], foeA)).toBe(0);
      expect(counts("Population Bomb", [absorbed(foeA), dealt(foeA), `|-hitcount|${foeA}|2`], foeA)).toBe(2);
      expect(counts("Double Hit", [absorbed(foeA), absorbed(foeA), absorbed(foeA), `|-hitcount|${foeA}|3`], foeA)).toBe(0);
    });
    it("a -hitcount that is not a number or outside the move's own target is refused or left alone", () => {
      expect(code(() => counts("Population Bomb", [absorbed(foeA), `|-hitcount|${foeA}|many`], foeA))).toBe("malformed_line");
      expect(counts("Population Bomb", [absorbed(foeA), `|-hitcount|${foeB}|1`], foeA)).toBe(0);
    });
  });

  it("a faint keeps only the hits of the fatal action, and a revived Pokemon returns with them (the engine resets at the faint, before the move adds its hits)", () => {
    const hits = (n: number): string[] => Array.from({ length: n }, () => "|-damage|p2a: Gamma|50/100");
    const faint = (...fatal: string[]): string[] => [...HEAD, ...TURN(1), ...hit(), ...END, ...TURN(2), "|move|p1a: Alpha|Double Hit|p2a: Gamma", ...fatal, "|faint|p2a: Gamma"];
    const revived = (lines: string[]): number => {
      const facts = run([...lines, ...END, ...TURN(3), "|-heal|p2a: Gamma|50/100|[from] move: Revival Blessing", "|switch|p2a: Gamma|Gamma, L50|50/100"]);
      return (mon(facts, "opponent", "a") as { times_attacked: number }).times_attacked;
    };
    // an earlier hit does not survive the faint; the fatal action's own hits do
    expect(revived(faint(...hits(2), "|-damage|p2a: Gamma|0 fnt"))).toBe(3);
    expect(revived(faint("|-damage|p2a: Gamma|0 fnt"))).toBe(1);
    // a faint from another cause (a residual) keeps none
    expect(revived([...HEAD, ...TURN(1), ...hit(), ...END, "|-damage|p2a: Gamma|0 fnt|[from] psn", "|faint|p2a: Gamma"])).toBe(0);
    // the revived Pokemon is hit again from the kept count, and a switch-out resets it as ever
    const again = run([...faint("|-damage|p2a: Gamma|0 fnt"), "|-heal|p2a: Gamma|50/100|[from] move: Revival Blessing", "|switch|p2a: Gamma|Gamma, L50|50/100", ...hit()]);
    expect(mon(again, "opponent", "a").times_attacked).toBe(2);
  });

  it("a Transform copies the target's count and clears the own moves used", () => {
    const facts = run([
      ...HEAD,
      request([{ id: "transform", maxpp: 10 }]),
      ...TURN(1),
      ...hit("p1b: Beta"),
      "|move|p1a: Alpha|Transform|p1b: Beta",
      "|-transform|p1a: Alpha|p1b: Beta|[from] move: Transform",
    ]);
    expect(mon(facts, "own", "a").times_attacked).toBe(1);
    expect(mon(facts, "own", "a").moves_used).toEqual([]);
    expect(code(() => run([...HEAD, "|-transform|p1a: Alpha|p2: Nobody"]))).toBe("unattributable_line");
  });
});

describe("the last move's result", () => {
  const result = (action: string[]): boolean | null => mon(run([...HEAD, ...TURN(1), ...action, ...END, ...TURN(2)]), "own", "a").last_move_failed;

  it("is failed after a cant, a miss or an immunity and not after a hit or a self-targeted success", () => {
    expect(result(["|cant|p1a: Alpha|par"])).toBe(true);
    expect(result(["|cant|p1a: Alpha|recharge"])).toBe(false);
    expect(result(["|move|p1a: Alpha|Tackle|p2a: Gamma|[miss]", "|-miss|p1a: Alpha|p2a: Gamma"])).toBe(true);
    expect(result(["|move|p1a: Alpha|Thunder Wave|p2a: Gamma", "|-immune|p2a: Gamma"])).toBe(true);
    expect(result(["|move|p1a: Alpha|Tackle|p2a: Gamma", "|-damage|p2a: Gamma|50/100"])).toBe(false);
    expect(result(["|move|p1a: Alpha|Swords Dance|p1a: Alpha", "|-boost|p1a: Alpha|atk|2"])).toBe(false);
    expect(result(["|-activate|p1a: Alpha|confusion", "|-damage|p1a: Alpha|90/100|[from] confusion"])).toBe(true);
  });

  it("is null when the lines cannot settle it", () => {
    expect(result(["|move|p1a: Alpha|Growl|p2a: Gamma", "|-fail|p1a: Alpha"])).toBeNull();
    expect(result(["|move|p1a: Alpha|Growl|p2a: Gamma", "|-unboost|p2a: Gamma|atk|0"])).toBeNull();
    expect(result(["|move|p1a: Alpha|Growl|p2a: Gamma"])).toBeNull();
    expect(result(["|move|p1a: Alpha|Metronome|p1a: Alpha", "|move|p1a: Alpha|Tackle|p2a: Gamma|[from] move: Metronome"])).toBeNull();
    // a reflected move overwrites the reflector's own last result
    const reflected = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Tackle|p2a: Gamma", "|-damage|p2a: Gamma|90/100", "|move|p2b: Delta|Growl|p1a: Alpha", "|move|p1a: Alpha|Growl|p2b: Delta|[from] ability: Magic Bounce", ...END, ...TURN(2)]);
    expect(mon(reflected, "own", "a").last_move_failed).toBeNull();
  });

  it("is reset by a switch and a Pokemon that did not act did not fail", () => {
    expect(result([])).toBe(false);
  });
});

describe("a blocking ability's cant", () => {
  const blocked = [...HEAD, ...TURN(1), "|move|p2a: Gamma|Self-Destruct||[still]", "|cant|p1b: Beta|ability: Damp|Self-Destruct|[of] p2a: Gamma", ...END, ...TURN(2)];

  it("is the failure of the Pokemon whose move it stopped, not an action of the holder", () => {
    const facts = run(blocked);
    expect(mon(facts, "own", "b").move_actions).toBe(0);
    expect(mon(facts, "own", "b").last_move_failed).toBe(false);
    expect(mon(facts, "opponent", "a").move_actions).toBe(1);
    expect(mon(facts, "opponent", "a").last_move_failed).toBe(true);
  });

  it("leaves a cant that names the Pokemon itself as it was", () => {
    const facts = run([...HEAD, ...TURN(1), "|cant|p1b: Beta|par", ...END, ...TURN(2)]);
    expect(mon(facts, "own", "b").move_actions).toBe(1);
    expect(mon(facts, "own", "b").last_move_failed).toBe(true);
  });
});

describe("stat changes this turn", () => {
  it("flags a boost and an unboost, resets at a turn but not at turn 1, and at a switch", () => {
    const facts = run([...HEAD, "|-unboost|p1a: Alpha|atk|1", ...TURN(1), "|-boost|p1b: Beta|spe|1"]);
    expect(mon(facts, "own", "a").stats_lowered_this_turn).toBe(true);
    expect(mon(facts, "own", "b").stats_raised_this_turn).toBe(true);
    const later = run([...HEAD, "|-unboost|p1a: Alpha|atk|1", ...TURN(1), ...END, ...TURN(2)]);
    expect(mon(later, "own", "a").stats_lowered_this_turn).toBe(false);
    const out = run([...HEAD, "|-unboost|p1a: Alpha|atk|1", "|switch|p1a: Alpha|Alpha, L50|100/100"]);
    expect(mon(out, "own", "a").stats_lowered_this_turn).toBe(false);
    expect(run([...HEAD, "|-boost|p2: Nobody|atk|1"]).turn).toBe(0);
  });

  it("a change of 0 (a stat at its limit) sets neither flag", () => {
    const facts = run([...HEAD, ...TURN(1), "|-boost|p1a: Alpha|evasion|0", "|-unboost|p1b: Beta|def|0"]);
    expect(mon(facts, "own", "a").stats_raised_this_turn).toBe(false);
    expect(mon(facts, "own", "b").stats_lowered_this_turn).toBe(false);
    const both = run([...HEAD, ...TURN(1), "|-boost|p1a: Alpha|atk|1", "|-boost|p1a: Alpha|def|0"]);
    expect(mon(both, "own", "a").stats_raised_this_turn).toBe(true);
    // a set boost (Belly Drum, Anger Point) is a raise
    const set = run([...HEAD, ...TURN(1), "|-setboost|p1a: Alpha|atk|6|[from] move: Belly Drum"]);
    expect(mon(set, "own", "a").stats_raised_this_turn).toBe(true);
    expect(mon(set, "own", "a").stats_lowered_this_turn).toBe(false);
  });
});

describe("a hit of 0 damage", () => {
  const hit = (at: string, before: string[], after: string): string[] => [...HEAD, ...TURN(1), ...before, "|move|p1b: Beta|Tackle|" + at, `|-damage|${at}|${after}`];

  it("a Pokemon at its last point of health that keeps it was hit, not hurt", () => {
    const own = run(hit("p1a: Alpha", ["|-damage|p1a: Alpha|1/150|[from] psn"], "1/150").concat(TURN(2), "|move|p1b: Beta|Tackle|p1a: Alpha", "|-damage|p1a: Alpha|1/150 psn"));
    expect(mon(own, "own", "a")).toMatchObject({ hurt_this_turn: false, times_attacked: 2, attackers_this_turn: ["own:b"] });
    const other = run([...hit("p2a: Gamma", ["|-sethp|p2a: Gamma|1/100|[from] move: Pain Split"], "1/100")]);
    expect(mon(other, "opponent", "a").hurt_this_turn).toBe(false);
  });

  it("any other damage line hurts, the first one that leaves one point too", () => {
    expect(mon(run(hit("p2a: Gamma", [], "1/100")), "opponent", "a").hurt_this_turn).toBe(true);
    expect(mon(run(hit("p2a: Gamma", ["|-damage|p2a: Gamma|1/100|[from] psn", "|-heal|p2a: Gamma|50/100"], "1/100")), "opponent", "a").hurt_this_turn).toBe(true);
    expect(mon(run(hit("p2a: Gamma", ["|-heal|p2a: Gamma|11/100"], "11/100")), "opponent", "a").hurt_this_turn).toBe(true);
    // it entered at one point, and one that was hurt earlier in the turn stays hurt
    expect(mon(run(hit("p2a: Gamma", ["|switch|p2a: Gamma|Gamma, L50|1/100 brn"], "1/100 brn")), "opponent", "a").hurt_this_turn).toBe(false);
    expect(mon(run(hit("p2a: Gamma", ["|-damage|p2a: Gamma|1/100|[from] psn"], "1/100")), "opponent", "a").hurt_this_turn).toBe(true);
  });
});

describe("berries and the last item", () => {
  const roster = (lines: string[], side: "own" | "opponent" = "own", name = "Alpha") => run([...HEAD, ...TURN(1), ...lines])[side].roster[name];

  it("an eaten berry sets both facts, a plain use or a gem only the last item", () => {
    expect(roster(["|-enditem|p1a: Alpha|Sitrus Berry|[eat]"])).toEqual({ ate_berry: true, last_item: "sitrusberry" });
    expect(roster(["|-enditem|p1a: Alpha|Chilan Berry|[weaken]"])).toEqual({ ate_berry: true, last_item: "chilanberry" });
    expect(roster(["|-enditem|p1a: Alpha|White Herb"])).toEqual({ ate_berry: false, last_item: "whiteherb" });
    expect(roster(["|-enditem|p1a: Alpha|Normal Gem|[from] gem"])).toEqual({ ate_berry: false, last_item: "normalgem" });
    expect(roster(["|-enditem|p1a: Alpha|Air Balloon"])).toEqual({ ate_berry: false, last_item: null });
    expect(roster(["|move|p1a: Alpha|Fling|p2a: Gamma", "|-enditem|p1a: Alpha|Air Balloon|[from] move: Fling"])).toEqual({ ate_berry: false, last_item: "airballoon" });
  });

  it("a theft or a removal sets neither, a stolen berry is eaten by the thief, a thrown item is the thrower's last item", () => {
    expect(roster(["|-enditem|p1a: Alpha|Leftovers|[from] move: Knock Off|[of] p2a: Gamma"])).toEqual({ ate_berry: false, last_item: null });
    expect(roster(["|-enditem|p1a: Alpha|Oran Berry|[from] stealeat|[move] Bug Bite|[of] p2a: Gamma"], "opponent", "Gamma")).toEqual({ ate_berry: true, last_item: null });
    expect(roster(["|-enditem|p1a: Alpha|Oran Berry|[from] stealeat|[move] Bug Bite|[of] p3a: Nobody"])).toEqual({ ate_berry: false, last_item: null });
    const thrown = ["|move|p1a: Alpha|Fling|p2a: Gamma", "|-damage|p2a: Gamma|90/100", "|-enditem|p1a: Alpha|Oran Berry|[from] move: Fling"];
    expect(roster(thrown)).toEqual({ ate_berry: false, last_item: "oranberry" });
    expect(roster(thrown, "opponent", "Gamma")).toEqual({ ate_berry: true, last_item: null });
    expect(roster(["|move|p1a: Alpha|Fling|p2a: Gamma", "|-damage|p2a: Gamma|90/100", "|-enditem|p1a: Alpha|Leppa Berry|[from] move: Fling"], "opponent", "Gamma")).toEqual({ ate_berry: false, last_item: null });
    expect(roster(["|-enditem|p1a: Alpha|Oran Berry|[from] move: Fling"], "opponent", "Gamma")).toEqual({ ate_berry: false, last_item: null });
    expect(roster(["|move|p1a: Alpha|Fling|p2: Fainted", "|-enditem|p1a: Alpha|Oran Berry|[from] move: Fling"], "opponent", "Gamma")).toEqual({ ate_berry: false, last_item: null });
  });

  it("a berry thrown at a Substitute or at a target that is missed is not eaten, whichever line comes first", () => {
    const fling = "|move|p1a: Alpha|Fling|p2a: Gamma";
    const hit = "|-damage|p2a: Gamma|90/100";
    const berry = "|-enditem|p1a: Alpha|Oran Berry|[from] move: Fling";
    const absorbed = "|-activate|p2a: Gamma|move: Substitute|[damage]";
    const protectedBy = "|-activate|p2a: Gamma|move: Protect";
    for (const lines of [[fling, absorbed, berry], [fling, hit, berry, absorbed], [fling, "|-end|p2a: Gamma|Substitute", berry], [fling, protectedBy, berry], [fling, hit, berry, protectedBy], [fling, "|-miss|p1a: Alpha|p2a: Gamma", berry], [fling, hit, berry, "|-immune|p2a: Gamma"]]) {
      expect(roster(lines, "opponent", "Gamma")).toEqual({ ate_berry: false, last_item: null });
      expect(roster(lines)).toEqual({ ate_berry: false, last_item: "oranberry" });
    }
    // a Pokemon that had eaten one before keeps that, and the next throw that lands is eaten
    expect(roster([`|-enditem|p2a: Gamma|Oran Berry|[eat]`, fling, absorbed, berry], "opponent", "Gamma")?.ate_berry).toBe(true);
    expect(roster([fling, hit, berry, "|", "|move|p1b: Beta|Tackle|p2a: Gamma", "|-miss|p1b: Beta|p2a: Gamma"], "opponent", "Gamma")?.ate_berry).toBe(true);
  });

  it("a berry thrown at an ally whose ability stops the throw is not eaten: the throw did no damage", () => {
    const thrown = ["|move|p1a: Alpha|Fling|p1b: Beta", "|-activate|p1b: Beta|ability: Telepathy", "|-enditem|p1a: Alpha|Oran Berry|[from] move: Fling"];
    expect(roster(thrown, "own", "Beta")).toEqual({ ate_berry: false, last_item: null });
    expect(roster(thrown)).toEqual({ ate_berry: false, last_item: "oranberry" });
  });

  it("a berry eaten again (Cud Chew) is eaten, but it is not the last item", () => {
    const eat = "|-enditem|p1a: Alpha|Oran Berry|[eat]";
    const again = ["|-activate|p1a: Alpha|ability: Cud Chew", eat];
    const back = "|-item|p1a: Alpha|Oran Berry|[from] move: Recycle";
    const knocked = [eat, back, "|-enditem|p1a: Alpha|Oran Berry|[from] move: Knock Off|[of] p2a: Gamma"];
    const sitrus = "|-enditem|p1a: Alpha|Sitrus Berry|[eat]";
    const last = (...lines: string[]) => roster(lines)?.last_item;
    expect(roster([...knocked, ...again])).toEqual({ ate_berry: true, last_item: null });
    expect(last(eat, "|-item|p2a: Gamma|Oran Berry|[from] ability: Pickup", ...again)).toBe(UNSETTLED);
    // it holds another item, which stays: only that one's end is its end
    const stolen = "|-item|p1a: Alpha|Sitrus Berry|[from] move: Thief|[of] p2a: Gamma";
    expect(last(...knocked, stolen, ...again)).toBe(null);
    expect(last(...knocked, stolen, ...again, sitrus)).toBe("sitrusberry");
    // it holds the same berry: that one, or the one of before?
    expect(last(eat, back, ...again)).toBe(UNSETTLED);
    expect(last(eat, back, ...again, eat)).toBe("oranberry");
    // it threw its berry, and Pickup took it: what was handed to it since may be eaten, or that one again
    const thrown = ["|-enditem|p1a: Alpha|Oran Berry|[from] move: Fling", "|-activate|p1b: Beta|ability: Symbiosis|Oran Berry|[of] p1a: Alpha"];
    expect(last(...thrown, "|-item|p2a: Gamma|Oran Berry|[from] ability: Pickup", ...again)).toBe(UNSETTLED);
    // an ability that only makes the berry stronger shows itself the same way
    expect(last("|-activate|p1a: Alpha|ability: Ripen", eat)).toBe("oranberry");
    expect(last(eat, "|-activate|p1b: Beta|ability: Ripen", sitrus)).toBe("sitrusberry");
    // the berry before was another Pokemon's, and what it holds itself is not known
    expect(last("|-enditem|p2a: Gamma|Oran Berry|[from] stealeat|[move] Bug Bite|[of] p1a: Alpha", ...again)).toBe(UNSETTLED);
  });

  it("an item that comes before the last line of the one it replaces is not taken for gone", () => {
    const [ripen, weaken] = ["|-activate|p1a: Alpha|ability: Ripen", "|-enditem|p1a: Alpha|Kebia Berry|[weaken]"];
    const eat = "|-enditem|p1a: Alpha|Kebia Berry|[eat]";
    const given = (item: string, to = "p1a: Alpha"): string => `|-activate|p1b: Beta|ability: Symbiosis|${item}|[of] ${to}`;
    const last = (...lines: string[]) => roster(lines)?.last_item;
    expect(last(eat, given("Lum Berry"), weaken, "|-enditem|p1a: Alpha|Lum Berry|[eat]")).toBe("lumberry");
    expect(last(eat, given("Lum Berry"), weaken, ripen, "|-enditem|p1a: Alpha|Lum Berry|[eat]")).toBe(UNSETTLED);
    // given to another Pokemon: it still holds nothing; two abilities that change places hand over no item
    expect(last(eat, "|-item|p1a: Alpha|Kebia Berry|[from] move: Recycle", "|-enditem|p1a: Alpha|Kebia Berry|[from] move: Knock Off", given("Lum Berry", "p2a: Gamma"), "|-activate|p1b: Beta|move: Skill Swap|Ripen|Cud Chew|[of] p1a: Alpha", ripen, eat)).toBe(null);
    // an item that is used before the line that hands it over, and replaced before it too
    expect(last("|-enditem|p1a: Alpha|White Herb", given("Kebia Berry"), "|-item|p1a: Alpha|White Herb|[from] move: Trick", ripen, eat)).toBe("kebiaberry");
    // an item taken and taken back; the line of an item stolen and used before says nothing of the one it was given
    const back = ["|-enditem|p1a: Alpha|Lum Berry|[silent]|[from] move: Thief", "|-item|p2a: Gamma|Lum Berry|[from] move: Thief|[of] p1a: Alpha", "|-item|p1a: Alpha|Lum Berry|[from] ability: Pickpocket|[of] p2a: Gamma"];
    expect(last(...back, "|-enditem|p1a: Alpha|White Herb", ripen, "|-enditem|p1a: Alpha|Lum Berry|[eat]")).toBe(UNSETTLED);
  });

  it("Recycle and Harvest give the item back (the last item is cleared); Pickup takes an unnamed Pokemon's", () => {
    expect(roster(["|-enditem|p1a: Alpha|Sitrus Berry|[eat]", "|-item|p1a: Alpha|Sitrus Berry|[from] move: Recycle"])).toEqual({ ate_berry: true, last_item: null });
    expect(roster(["|-item|p1a: Alpha|Sitrus Berry|[from] ability: Static"])).toEqual({ ate_berry: false, last_item: null });
    expect(roster(["|-item|p1a: Alpha|Sitrus Berry"])).toEqual({ ate_berry: false, last_item: null });
    const taken = ["|-enditem|p1a: Alpha|Sitrus Berry|[eat]", "|-item|p2a: Gamma|Sitrus Berry|[from] ability: Pickup"];
    expect(roster(taken)?.last_item).toBe(UNSETTLED);
    expect(roster(["|-enditem|p1a: Alpha|Sitrus Berry|[eat]", "|-item|p2a: Gamma|Lum Berry|[from] ability: Pickup"])?.last_item).toBe("sitrusberry");
  });
});

describe("own moves used", () => {
  it("lists the own moves the own move lines used, from the request's PP-carrying moves, by position", () => {
    const facts = run([
      ...HEAD,
      REQUEST,
      ...TURN(1),
      "|move|p1a: Alpha|Tackle|p2a: Gamma",
      "|move|p1b: Beta|Protect|p1b: Beta",
      "|-singleturn|p1b: Beta|Protect",
      "|move|p2a: Gamma|Tackle|p1a: Alpha",
      "|move|p1b: Beta|Struggle|p2a: Gamma",
      "|move|p1b: Beta|Round|p2a: Gamma|[from] move: Round",
      ...END,
    ]);
    expect(mon(facts, "own", "a").moves_used).toEqual(["tackle"]);
    expect(mon(facts, "own", "b").moves_used).toEqual(["protect"]);
    expect(mon(facts, "opponent", "a").moves_used).toBeNull();
  });

  it("a PP-deducting action source counts, an external one does not, and a switch or a swap moves the request with the position", () => {
    const own = request([{ id: "round", maxpp: 10 }]);
    const used = (lines: string[]): string[] => mon(run([...HEAD, own, ...TURN(1), ...lines]), "own", "a").moves_used as string[];
    expect(used(["|move|p1a: Alpha|Round|p2a: Gamma|[from] move: Round"])).toEqual(["round"]);
    expect(used(["|move|p1a: Alpha|Round|p2a: Gamma|[from] ability: Dancer"])).toEqual([]);
    const swapped = run([...HEAD, request([{ id: "tackle", maxpp: 10 }], [{ id: "protect", maxpp: 10 }]), ...TURN(1), "|swap|p1a: Alpha|1", "|move|p1a: Beta|Protect|p1a: Beta", "|-singleturn|p1a: Beta|Protect"]);
    expect(mon(swapped, "own", "a").moves_used).toEqual(["protect"]);
    expect(mon(swapped, "own", "b").moves_used).toEqual([]);
    const half = run([...HEAD, request([{ id: "tackle", maxpp: 10 }], []), ...TURN(1), "|swap|p1a: Alpha|1", "|swap|p1a: Beta|1"]);
    expect(mon(half, "own", "a").moves_used).toEqual([]);
    const gone = run([...HEAD, own, ...TURN(1), "|switch|p1a: Alpha|Alpha, L50|100/100", "|move|p1a: Alpha|Round|p2a: Gamma"]);
    expect(mon(gone, "own", "a").moves_used).toEqual([]);
    const noList = run([...HEAD, "|request|{}", "|request|not json", "|request|null", `|request|${JSON.stringify({ active: [{}, { moves: [{ id: 3 }] }] })}`, ...TURN(1), "|move|p1a: Alpha|Tackle|p2a: Gamma"]);
    expect(mon(noList, "own", "a").moves_used).toEqual([]);
  });
});

describe("faints, the field's last move, pending slots and volatiles", () => {
  it("counts a side's faints and keeps the position empty", () => {
    const facts = run([...HEAD, ...TURN(1), "|faint|p2a: Gamma", "|faint|p1b: Beta"]);
    expect(facts.opponent.total_fainted).toBe(1);
    expect(facts.own.total_fainted).toBe(1);
    expect(facts.opponent.active.a).toBeNull();
    expect(facts.field_last_move).toBeNull();
    expect(code(() => run([...HEAD, "|faint|p2c: Nobody"]))).toBe("unattributable_line");
  });

  it("holds the latest move line's id as the field's last move, whatever its tag", () => {
    expect(run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Tackle|p2a: Gamma", "|move|p2a: Gamma|Growl|p1a: Alpha|[from] move: Metronome"]).field_last_move).toBe("growl");
  });

  it("a slot move that another move called (Wish through Sleep Talk) opens its slot unless a fail follows", () => {
    const called = [...HEAD, ...TURN(1), "|cant|p1a: Alpha|slp", "|move|p1a: Alpha|Sleep Talk|p1a: Alpha", "|move|p1a: Alpha|Wish|p1a: Alpha|[from] move: Sleep Talk"];
    expect(run([...called, ...END, ...TURN(2)]).own.pending_slot).toEqual({ a: { wish: { started_turn: 1, after_residual: false, remaining: 1 } } });
    expect(run([...called, "|-fail|p1a: Alpha", ...END, ...TURN(2)]).own.pending_slot).toEqual({});
    // a called move that creates no slot opens none, and a Future Sight called by Metronome lands on its target's slot
    expect(run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Metronome|p1a: Alpha", "|move|p1a: Alpha|Tackle|p2a: Gamma|[from] move: Metronome", ...END, ...TURN(2)]).own.pending_slot).toEqual({});
    const future = [...HEAD, ...TURN(1), "|move|p1a: Alpha|Metronome|p1a: Alpha", "|move|p1a: Alpha|Future Sight|p2a: Gamma|[from] move: Metronome", "|-start|p1a: Alpha|move: Future Sight", ...END, ...TURN(2), ...END, ...TURN(3)];
    expect(run(future).opponent.pending_slot.a?.futuremove?.remaining).toBe(1);
  });

  it("a Wish lasts two turn residuals from its start and a Future Sight three; a failure cancels it; a landing is a hit of its user", () => {
    const wish = [...HEAD, ...TURN(1), "|move|p1a: Alpha|Wish|p1a: Alpha", ...END];
    expect(run([...wish, ...TURN(2)]).own.pending_slot).toEqual({ a: { wish: { started_turn: 1, after_residual: false, remaining: 1 } } });
    expect(run([...wish, ...TURN(2), ...END]).own.pending_slot).toEqual({});
    expect(run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Wish|p1a: Alpha", "|-fail|p1a: Alpha"]).own.pending_slot).toEqual({});
    expect(run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Wish|p1a: Alpha", "|-fail|p1b: Beta"]).own.pending_slot).toEqual({});
    const future = [...HEAD, ...TURN(1), "|move|p1a: Alpha|Future Sight|p2a: Gamma", "|-start|p1a: Alpha|move: Future Sight", ...END];
    expect(run([...future, ...TURN(2), ...END, ...TURN(3)]).opponent.pending_slot.a?.futuremove?.remaining).toBe(1);
    const landed = run([...future, ...TURN(2), ...END, ...TURN(3), "|", "|-end|p2a: Gamma|move: Future Sight", "|-damage|p2a: Gamma|60/100", ...END, ...TURN(4)]);
    expect(mon(landed, "opponent", "a").times_attacked).toBe(1);
    expect(mon(landed, "opponent", "a").attackers_this_turn).toEqual([]);
    expect(landed.opponent.pending_slot).toEqual({});
    const midTurn = run([...future, ...TURN(2), ...END, ...TURN(3), "|", "|-end|p2a: Gamma|move: Future Sight", "|-damage|p2a: Gamma|60/100"]);
    expect(mon(midTurn, "opponent", "a").attackers_this_turn).toEqual(["own:a"]);
    // the user left play: the attacker's position is not the channel's to place
    const left = run([...future, ...TURN(2), "|switch|p1a: Zeta|Zeta, L50|100/100", ...END, ...TURN(3), "|", "|-end|p2a: Gamma|move: Future Sight", "|-damage|p2a: Gamma|60/100"]);
    expect(mon(left, "opponent", "a").attackers_this_turn).toBeNull();
    expect(mon(left, "opponent", "a").times_attacked).toBe(1);
    expect(run([...HEAD, ...TURN(1), "|-end|p2a: Gamma|move: Future Sight"]).turn).toBe(1);
    expect(run([...HEAD, ...TURN(1), "|-end|p2a: Gamma|Stockpile"]).turn).toBe(1);
    // a target named without a position (fainted) is placed by where it last stood; a second use after the first lapsed starts again
    const fainted = run([...HEAD, ...TURN(1), "|faint|p2a: Gamma", "|move|p1a: Alpha|Future Sight|p2: Gamma", ...END]);
    expect(Object.keys(fainted.opponent.pending_slot)).toEqual(["a"]);
    const again = run([...wish, ...TURN(2), ...END, ...TURN(3), "|move|p1a: Alpha|Wish|p1a: Alpha", ...END, ...TURN(4)]);
    expect(again.own.pending_slot.a?.wish?.started_turn).toBe(3);
    const early = run([...HEAD, "|move|p1a: Alpha|Wish|p1a: Alpha", ...TURN(1)]);
    expect(early.own.pending_slot.a?.wish).toEqual({ started_turn: 0, after_residual: true, remaining: 2 });
  });

  it("forgets the volatiles a field condition's start takes off every Pokemon on the field (Gravity ends Magnet Rise), and no others", () => {
    const lines = [...HEAD, ...TURN(1), "|-start|p1a: Alpha|Magnet Rise", "|-start|p2a: Gamma|Telekinesis", "|-start|p2b: Delta|move: Taunt", "|-start|p1b: Beta|Magnet Rise"];
    const before = run(lines);
    expect(Object.keys(mon(before, "own", "a").volatile_started)).toEqual(["magnetrise"]);
    const after = run([...lines, "|-fieldstart|move: Gravity", "|-activate|p1a: Alpha|move: Gravity"]);
    expect(mon(after, "own", "a").volatile_started).toEqual({});
    expect(mon(after, "own", "b").volatile_started).toEqual({});
    expect(mon(after, "opponent", "a").volatile_started).toEqual({});
    expect(Object.keys(mon(after, "opponent", "b").volatile_started)).toEqual(["taunt"]);
    // another field condition removes nothing
    expect(Object.keys(mon(run([...lines, "|-fieldstart|move: Trick Room"]), "own", "a").volatile_started)).toEqual(["magnetrise"]);
  });

  it("dates volatiles from their start line and forgets them at the end", () => {
    const facts = run([...HEAD, ...TURN(1), "|-start|p1a: Alpha|move: Taunt", ...END, ...TURN(2), "|-start|p1a: Alpha|confusion", "|-end|p1a: Alpha|confusion", "|-start|p1b: Beta|typechange|Fire"]);
    expect(mon(facts, "own", "a").volatile_started).toEqual({ taunt: { started_turn: 1, after_residual: false } });
    // the type message is protocol text, no volatile of the engine
    expect(mon(facts, "own", "b").volatile_started).toEqual({});
    expect(code(() => run([...HEAD, "|-start|p1a: Alpha|"]))).toBe("malformed_line");
    expect(run([...HEAD, "|-start|p1c: Nobody|confusion", "|-end|p1c: Nobody|confusion"]).turn).toBe(0);
    expect(mon(run([...HEAD, "|-start|p1a: Alpha|move: Taunt", "|-start|p1a: Alpha|move: Taunt"]), "own", "a").volatile_started.taunt?.after_residual).toBe(true);
  });

  it("ends every numbered or stat-suffixed form of a volatile at its end line", () => {
    const stock = [...HEAD, ...TURN(1), "|-start|p1a: Alpha|stockpile1", ...END, ...TURN(2), "|-start|p1a: Alpha|stockpile2", "|-start|p1a: Alpha|perish3", "|-start|p1b: Beta|stockpile1"];
    expect(Object.keys(mon(run(stock), "own", "a").volatile_started)).toEqual(["perish", "stockpile"]);
    const ended = run([...stock, "|-end|p1a: Alpha|Stockpile"]);
    expect(Object.keys(mon(ended, "own", "a").volatile_started)).toEqual(["perish"]);
    expect(Object.keys(mon(ended, "own", "b").volatile_started)).toEqual(["stockpile"]);
    const stat = run([...HEAD, "|-start|p1a: Alpha|protosynthesisatk", "|-end|p1a: Alpha|Protosynthesis"]);
    expect(mon(stat, "own", "a").volatile_started).toEqual({});
  });

  it("keeps a numbered volatile under one name, with its first start", () => {
    const facts = run([...HEAD, ...TURN(1), "|-start|p1a: Alpha|perish3", ...END, ...TURN(2), "|-start|p1a: Alpha|perish2", "|-start|p1a: Alpha|perish1", "|-start|p1a: Alpha|perish0"]);
    expect(mon(facts, "own", "a").volatile_started).toEqual({ perish: { started_turn: 1, after_residual: false } });
  });

  it("keeps out what the engine does not call a volatile: the type messages, an ability's count and a slot condition's start", () => {
    const lines = [...HEAD, ...TURN(1), "|-start|p1a: Alpha|typechange|Fire", "|-start|p1a: Alpha|typeadd|Ghost", "|-start|p1a: Alpha|fallen3|[silent]", "|move|p1b: Beta|Future Sight|p2a: Gamma", "|-start|p1b: Beta|move: Future Sight", "|-start|p1b: Beta|move: Taunt", ...END];
    expect(mon(run(lines), "own", "a").volatile_started).toEqual({});
    expect(Object.keys(mon(run(lines), "own", "b").volatile_started)).toEqual(["taunt"]);
    // the target's slot condition ends with its own line, which names the target
    expect(Object.keys(mon(run([...lines, ...TURN(2), ...END, ...TURN(3), "|-end|p2a: Gamma|move: Future Sight"]), "own", "b").volatile_started)).toEqual(["taunt"]);
  });

  it("a move that removes volatiles takes them off its user unless it has just copied them", () => {
    const held = [...HEAD, ...TURN(1), "|-start|p1a: Alpha|move: Focus Energy", "|-start|p1a: Alpha|move: Dragon Cheer", ...END, ...TURN(2)];
    // copying nothing: both are gone, with no line of their own
    const none = run([...held, "|move|p1a: Alpha|Psych Up|p2a: Gamma", "|-copyboost|p1a: Alpha|p2a: Gamma|[from] move: Psych Up"]);
    expect(mon(none, "own", "a").volatile_started).toEqual({});
    // copying one of them back: that one stays (the silent start comes before the copy line)
    const copied = run([...held, "|move|p1a: Alpha|Psych Up|p2a: Gamma", "|-start|p1a: Alpha|move: Focus Energy|[silent]", "|-copyboost|p1a: Alpha|p2a: Gamma|[from] move: Psych Up"]);
    expect(Object.keys(mon(copied, "own", "a").volatile_started)).toEqual(["focusenergy"]);
    // another volatile is not the move's to remove, and the same line from a move that is not listed removes nothing
    const other = run([...held, "|-start|p1a: Alpha|move: Taunt", "|move|p1a: Alpha|Psych Up|p2a: Gamma", "|-copyboost|p1a: Alpha|p2a: Gamma|[from] move: Psych Up"]);
    expect(Object.keys(mon(other, "own", "a").volatile_started)).toEqual(["taunt"]);
    const unlisted = run([...held, "|move|p1a: Alpha|Skill Swap|p2a: Gamma", "|-copyboost|p1a: Alpha|p2a: Gamma|[from] move: Skill Swap"]);
    expect(Object.keys(mon(unlisted, "own", "a").volatile_started)).toEqual(["dragoncheer", "focusenergy"]);
    expect(run([...held, "|-copyboost|p1a: Alpha|p2a: Gamma"]).turn).toBe(2);
  });
});

describe("an Illusion", () => {
  it("makes the Pokemon at its position unknown from the replace until it leaves play", () => {
    const lines = [...HEAD, ...TURN(1), "|move|p2a: Gamma|Tackle|p1a: Alpha", "|-damage|p1a: Alpha|90/100", "|replace|p2a: Zorua|Zorua, L50", "|-end|p2a: Zorua|Illusion"];
    const facts = run(lines);
    expect(facts.opponent.active.a).toEqual({ name: "Zorua", unknown: true });
    expect(facts.opponent.roster.Gamma).toEqual({ ate_berry: null, last_item: null });
    expect(facts.opponent.roster.Zorua).toEqual({ ate_berry: null, last_item: null });
    const out = run([...lines, "|", "|upkeep", ...TURN(2), "|switch|p2a: Gamma|Gamma, L50|100/100"]);
    expect(mon(out, "opponent", "a").name).toBe("Gamma");
    expect(code(() => run([...HEAD, "|replace|p2c: Nobody|Nobody, L50"]))).toBe("unattributable_line");
    expect(code(() => run([...HEAD, "|replace|p2a: Zorua|Zorua, L50"].slice(0, 6).concat(["|replace|p2a: Zorua|Zorua, L50"])))).toBe("none");
  });
});

describe("refusals", () => {
  it("a line it cannot place is a typed refusal that quotes nothing, sticky from that line on", () => {
    expect(code(() => run([...HEAD, "|move|p3a: Nobody|Tackle|p2a: Gamma"]))).toBe("unattributable_line");
    expect(code(() => run([...HEAD, "|move|p1a: Alpha||p2a: Gamma"]))).toBe("malformed_line");
    expect(code(() => run([...HEAD, "|switch|p1: Alpha|Alpha, L50|100/100"]))).toBe("unattributable_line");
    expect(code(() => run([...HEAD, "|swap|p1a: Alpha|7"]))).toBe("unattributable_line");
    expect(code(() => run([...HEAD, "|turn|x"]))).toBe("malformed_line");
    expect(code(() => run([...HEAD, ...TURN(3), "|turn|2"]))).toBe("malformed_line");
    expect(code(() => run([...HEAD, "|-enditem|nobody|Leftovers"]))).toBe("unattributable_line");
    const reader = new HistoryFactsReader("p1", data);
    for (const line of HEAD) reader.feed(line);
    reader.feed("|faint|p2c: Nobody");
    reader.feed("|move|p1a: Alpha|Tackle|p2a: Gamma");
    const error = (() => {
      try {
        reader.facts();
      } catch (e) {
        return e as HistoryFactsError;
      }
      return null;
    })();
    expect(error?.message).toBe(`history-facts: unattributable_line at line ${HEAD.length}`);
    expect(error?.line).toBe(HEAD.length);
    expect(new HistoryFactsError("bad_player", null).message).toBe("history-facts: bad_player");
  });

  it("reads the same channel from the other seat", () => {
    const facts = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Tackle|p2a: Gamma", "|-damage|p2a: Gamma|50/100"], "p2");
    expect(mon(facts, "own", "a").times_attacked).toBe(1);
    expect(mon(facts, "opponent", "a").move_actions).toBe(1);
  });
});

describe("odd input", () => {
  const bare = (line: string): string => {
    const { ally_side_moves: _ally, external_action_sources: _external, ...required } = data;
    const reader = new HistoryFactsReader("p1", required);
    for (const l of HEAD) reader.feed(l);
    reader.feed(line);
    reader.feed("|turn|1"); // a refusal is sticky, a fine line goes on
    try {
      reader.facts();
      return "none";
    } catch (error) {
      return (error as HistoryFactsError).code;
    }
  };

  it("takes lines with missing fields without a throw: they are no-ops or typed refusals", () => {
    expect(bare("nonsense")).toBe("malformed_line");
    for (const line of ["|request", "|cant", "|-fail", "|-notarget", "|-miss", "|-immune", "|-boost", "|-unboost", "|-item", "|-transform", "|-activate", "|-damage", "|upkeep", "|win|Ann", "|-weather|none"]) {
      expect(["none", "unattributable_line"], line).toContain(bare(line));
    }
    for (const line of ["|switch", "|swap", "|replace", "|faint", "|move", "|-enditem", "|-start", "|-end"]) {
      expect(["malformed_line", "unattributable_line"], line).toContain(bare(line));
    }
    expect(bare("|turn")).toBe("malformed_line");
  });

  it("a condition id outside the data has no span, and an action named without a target still counts", () => {
    const facts = run([...HEAD, ...TURN(1), "|move|p1a: Alpha|Wish", "|move|p1b: Beta|Tackle|", "|-boost|p1a: Alpha|atk|0", "|move|p1a: Alpha|Growl|p1a: Alpha", "|-unboost|p1a: Alpha|atk|0"]);
    expect(mon(facts, "own", "a").move_actions).toBe(2);
    expect(facts.own.pending_slot).toEqual({});
  });
});
