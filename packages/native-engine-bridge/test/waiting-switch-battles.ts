// Battles aimed at one state: a side switches both Pokemon, the first one in has to leave again at once, and the partner's switch
// still waits. The pinned engine then refuses the Pokemon the waiting switch brings in, so the forced switch's list must leave it out.
//
// In this format one effect asks for a replacement inside the switch phase: Emergency Exit after the damage of an entry hazard. Its
// holders are Golisopod, a Gardevoir whose Trace copied it, and a Ditto that Imposter turned into a Golisopod. Eject Button and Red Card
// answer a move, and a Pokemon that a hazard knocks out is replaced at the end of the turn: the teams hold those too, and the tally
// counts how often each was in the state without a request.
//
// The other way round, one effect ends a waiting switch without a switch: Commander, when Dondozo comes in first beside a Tatsugiri that
// is to leave. A third of the battles aim at that. A later forced switch of the turn must then offer the Pokemon again. Those teams also
// hold what changes places or the bench within a turn (Ally Switch, Revival Blessing, Dragon Tail, Roar), and every forced switch of
// one Pokemon is compared, not only the aimed ones.
import { compareBattles, type BattleBackend, type BattleTrace, type MaskEntry, readBattleTrace } from "@areneon/differential/battle";
import { type Actor, CloneJudge, type Engine, type PokemonSet, recordBattleTrace, requestHash, resolveFormat, validateTeam } from "@areneon/showdown-bridge";

type Seat = "p1" | "p2";
const SEATS: readonly Seat[] = ["p1", "p2"];
const foe = (seat: Seat): Seat => (seat === "p1" ? "p2" : "p1");

export type Holder = "own" | "trace" | "imposter" | "other";

/** `waits`: an own switch of the turn is still in the engine's queue; `cancelled`: one is neither there nor done; `plain`: neither. */
export type CaseKind = "waits" | "cancelled" | "plain";

/** One forced switch of `seat` that asks for one Pokemon. */
export interface WaitingCase {
  kind: CaseKind;
  /** Whether the own channel of the turn shows an own Commander, and what else it shows of the turn before the request. */
  commander: boolean;
  events: string[];
  step: number;
  seat: Seat;
  holder: Holder;
  /** Whether a switch of the other side waits too. */
  both: boolean;
  /** The team slots of the own switches that wait or were cancelled, from the engine's queue. */
  waiting: number[];
  /** Every `pass, switch N` (or `switch N, pass`) the pinned engine takes, judged on a copy of the battle. */
  accepted: string[];
  /** With the waiting Pokemon (what a list without the rule offers), or without the one of the cancelled switch (a list that misses the cancellation). */
  wrong: string[];
}

export interface AimedBattle {
  trace: BattleTrace;
  cases: WaitingCase[];
  /** Entries in the state that must not ask for a replacement: a hazard's knock-out, an Eject Button or a Red Card holder that a hazard hurt. */
  quiet: { knocked_out: number; eject_button: number; red_card: number };
}

/** A small seeded generator (mulberry32), so a battle is a function of its number. */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const ZERO = { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const FULL = { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 };
const mon = (species: string, ability: string, item: string, moves: string[]): PokemonSet => ({ name: species, species, item, ability, moves, nature: "Hardy", gender: "", evs: { ...ZERO }, ivs: { ...FULL }, level: 50 }) as PokemonSet;

/** Two setters of both hazards, the three holders, and one that carries an item or a weakness the quiet cases need. */
function team(next: () => number): PokemonSet[] {
  const last = [
    mon("Charizard", "Blaze", "", ["Air Slash", "Protect"]),
    mon("Clefable", "Unaware", "Eject Button", ["Moonblast", "Protect"]),
    mon("Clefable", "Unaware", "Red Card", ["Moonblast", "Protect"]),
  ][Math.floor(next() * 3)] as PokemonSet;
  return [
    mon("Garchomp", "Rough Skin", "Focus Sash", ["Stealth Rock", "Spikes", "Dragon Claw", "Protect"]),
    mon("Gliscor", "Sand Veil", "Sitrus Berry", ["Stealth Rock", "Spikes", "Knock Off", "Protect"]),
    mon("Golisopod", "Emergency Exit", "", ["Aqua Jet", "Leech Life", "Protect"]),
    mon("Gardevoir", "Trace", "", ["Dazzling Gleam", "Skill Swap", "Life Dew", "Protect"]),
    mon("Ditto", "Imposter", "", ["Transform"]),
    last,
  ];
}

/** Tatsugiri beside a faster partner that brings Dondozo in, and what else can move a Pokemon within a turn. */
function commanderTeam(next: () => number): PokemonSet[] {
  const tatsugiri = ["Tatsugiri", "Tatsugiri-Droopy", "Tatsugiri-Stretchy"][Math.floor(next() * 3)] as string;
  return [
    mon(tatsugiri, "Commander", "", ["Muddy Water", "Protect"]),
    mon("Jolteon", "Volt Absorb", "", ["Thunderbolt", "Protect"]),
    mon("Dondozo", "Unaware", next() < 0.5 ? "Red Card" : "Eject Button", ["Wave Crash", "Protect"]),
    mon("Pawmot", "Volt Absorb", "", ["Revival Blessing", "Close Combat", "Protect"]),
    mon("Golisopod", "Emergency Exit", "", ["Aqua Jet", "Leech Life", "Protect"]),
    mon("Starmie", "Natural Cure", "", ["Ally Switch", "Surf", "Protect"]),
  ];
}

/** Two that can knock Dondozo out in one turn, and two that drag. */
function hunterTeam(): PokemonSet[] {
  const strong = (m: PokemonSet, stat: "atk" | "spa"): PokemonSet => ({ ...m, evs: { ...ZERO, [stat]: 32 } });
  return [
    strong(mon("Meowscarada", "Overgrow", "", ["Flower Trick", "Protect"]), "atk"),
    strong(mon("Gardevoir", "Trace", "", ["Moonblast", "Protect"]), "spa"),
    mon("Garchomp", "Rough Skin", "Focus Sash", ["Stealth Rock", "Spikes", "Dragon Tail", "Protect"]),
    mon("Charizard", "Blaze", "", ["Roar", "Air Slash", "Protect"]),
    mon("Golisopod", "Emergency Exit", "", ["Aqua Jet", "Leech Life", "Protect"]),
    mon("Ditto", "Imposter", "", ["Transform"]),
  ];
}

/** The first turn of the Commander case for its side: Tatsugiri and Jolteon lead with Dondozo behind, and both leave, Jolteon for Dondozo. */
function commanding(next: () => number): Actor {
  const rest = aimed(next);
  return (request, context) => {
    const legal = request.legal?.choices ?? [];
    const pick = (from: readonly string[]): string => from[Math.floor(next() * from.length)] as string;
    if (request.phase === "preview") return pick(legal.filter((c) => /^team (?:12|21)/.test(c) && c.includes("3")));
    const mine = (request.request.side as { pokemon: { ident: string; active: boolean; condition: string }[] }).pokemon;
    const at = (name: string): number => mine.findIndex((m) => m.ident.includes(name));
    const [leaves, partner, dondozo] = [at("Tatsugiri"), at("Jolteon"), at("Dondozo")];
    const aim = legal.filter((c) => parts(c).length === 2 && parts(c).every(isSwitch) && parts(c)[partner] === `switch ${dondozo + 1}`);
    return request.phase === "move" && leaves >= 0 && leaves < 2 && partner < 2 && aim.length > 0 && next() < 0.8 ? pick(aim) : rest(request, context);
  };
}

/** The other side of it: Meowscarada and Gardevoir lead and strike the place Jolteon stands on, which the field shows. */
function hunting(next: () => number): Actor {
  const rest = aimed(next);
  return (request, context) => {
    const legal = request.legal?.choices ?? [];
    if (request.phase === "preview") {
      const lead = legal.filter((c) => /^team (?:12|21)/.test(c));
      return lead[Math.floor(next() * lead.length)] as string;
    }
    const other = foe(request.player as Seat);
    const seen = (context?.channel ?? []).findLast((l) => l.startsWith(`|switch|${other}`) && /: (?:Jolteon|Dondozo)\|/.test(l));
    const place = seen?.startsWith(`|switch|${other}a`) === true ? 1 : 2;
    const both = `move 1 ${place}, move 1 ${place}`;
    // Flower Trick and Moonblast are each the first move of their own.
    return request.phase === "move" && seen !== undefined && legal.includes(both) && next() < 0.8 ? both : rest(request, context);
  };
}

const parts = (choice: string): string[] => choice.split(", ");
const isSwitch = (part: string | undefined): boolean => part?.startsWith("switch ") === true;

/** The moves that change places or the bench within a turn. */
const MOVING = ["Ally Switch", "Revival Blessing", "Dragon Tail", "Roar"];

/** Sets the hazards first, then switches both Pokemon as often as it can; every other choice is a seeded one of the legal list. */
function aimed(next: () => number): Actor {
  return (request, context) => {
    const legal = request.legal?.choices ?? [];
    const pick = (from: readonly string[]): string => from[Math.floor(next() * from.length)] as string;
    if (request.phase !== "move") return pick(legal);
    const lines = context?.channel ?? [];
    const other = foe(request.player as Seat);
    const layers = (hazard: string): number => lines.filter((l) => l.startsWith(`|-sidestart|${other}: `) && l.endsWith(hazard)).length;
    const active = (request.request.active as { moves: { move: string }[] }[]).map((a) => a.moves.map((m) => m.move));
    const uses = (choice: string, moves: readonly string[]): number => parts(choice).filter((p, i) => moves.some((m) => p.split(" ").slice(0, 2).join(" ") === `move ${(active[i] ?? []).indexOf(m) + 1}`)).length;
    const wanted = [layers("Stealth Rock") < 1 ? "Stealth Rock" : null, layers("Spikes") < 3 ? "Spikes" : null].filter((m) => m !== null);
    const sets = (choice: string): number => uses(choice, wanted);
    const most = Math.max(...legal.map(sets));
    if (most > 0) return pick(legal.filter((c) => sets(c) === most));
    const double = legal.filter((c) => parts(c).length === 2 && parts(c).every(isSwitch));
    if (double.length > 0 && next() < 0.6) {
      // Gardevoir copies Emergency Exit only from a Golisopod that already stands across.
      const mine = (request.request.side as { pokemon: { ident: string }[] }).pokemon.findIndex((m) => m.ident.endsWith("Gardevoir")) + 1;
      const across = ["a", "b"].some((slot) => lines.findLast((l) => l.startsWith(`|switch|${other}${slot}: `))?.includes(": Golisopod|") === true);
      const tracing = across ? double.filter((c) => parts(c).includes(`switch ${mine}`)) : [];
      return pick(tracing.length > 0 && next() < 0.7 ? tracing : double);
    }
    const moving = legal.filter((c) => uses(c, MOVING) > 0);
    return pick(moving.length > 0 && next() < 0.5 ? moving : legal);
  };
}

/** What can change places or the bench within a turn, by its line. */
const EVENTS: readonly (readonly [string, RegExp])[] = [
  ["faint", /^\|faint\|/],
  ["drag", /^\|drag\|/],
  ["ally_switch", /^\|swap\|/],
  ["revival", /^\|move\|[^|]*\|Revival Blessing\|/],
  ["mega", /^\|-mega\|/],
];

interface LiveMon {
  name: string;
  hp: number;
  switchFlag: unknown;
  ability: string;
  baseAbility: string;
  transformed: boolean;
}

const holderOf = (mon: LiveMon | undefined): Holder => {
  if (mon?.ability !== "emergencyexit") return "other";
  if (mon.transformed) return "imposter";
  return mon.baseAbility === "emergencyexit" ? "own" : mon.baseAbility === "trace" ? "trace" : "other";
};

/** The Pokemon that an entry hazard hurt in `lines`, and whether that knocked it out. */
function hurtByHazard(lines: readonly string[]): { name: string; fainted: boolean }[] {
  return lines.flatMap((line) => {
    const m = /^\|-damage\|(p[12])[ab]: ([^|]+)\|([^|]+)\|\[from\] (?:Stealth Rock|Spikes)$/.exec(line);
    return m === null ? [] : [{ name: `${m[1] as string}: ${m[2] as string}`, fainted: (m[3] as string) === "0 fnt" }];
  });
}

/** Battle `n` of the aimed corpus, recorded on the pinned engine. */
export async function aimedBattle(engine: Engine, format_id: string, n: number, max_turns = 40): Promise<AimedBattle> {
  const next = seeded(0x5eed0000 + n);
  // Every third battle aims at Commander, with its side in turn.
  const commander: Seat | null = n % 3 === 2 ? (SEATS[Math.floor(n / 3) % 2] as Seat) : null;
  const teams = commander === null ? { p1: team(next), p2: team(next) } : commander === "p1" ? { p1: commanderTeam(next), p2: hunterTeam() } : { p1: hunterTeam(), p2: commanderTeam(next) };
  const actor = (seat: Seat, seed: number): Actor => (commander === null ? aimed(seeded(seed)) : seat === commander ? commanding(seeded(seed)) : hunting(seeded(seed)));
  for (const seat of SEATS) {
    const found = validateTeam(engine, resolveFormat(engine, format_id), teams[seat]);
    if (!found.valid) throw new Error(`an aimed team is not legal: ${JSON.stringify(found)}`);
  }
  const live: { moves: Seat[]; queued: { seat: Seat; slot: number }[]; forced: Record<Seat, { holder: Holder; verdicts: Map<string, boolean> } | null> }[] = [];
  const { trace: raw } = await recordBattleTrace(
    engine,
    { battle_id: `waiting-switch/${n}`, format_id, seed: `sodium,${(0x3a17000000 + n).toString(16).padStart(32, "0")}`, teams, actors: { p1: actor("p1", 2 * n + 1), p2: actor("p2", 2 * n + 2) }, max_turns },
    {
      onStep: (_step, battle) => {
        const forced: (typeof live)[number]["forced"] = { p1: null, p2: null };
        for (const [i, seat] of SEATS.entries()) {
          const side = battle.sides[i];
          const request = side.activeRequest as { forceSwitch?: boolean[] } | null;
          if (battle.ended === true || request?.forceSwitch === undefined) continue;
          const must = request.forceSwitch;
          const size = (side.pokemon as unknown[]).length;
          // Every place of the team for the one that must leave, asked of the engine itself: not a list of ours.
          const asked = must.filter(Boolean).length === 1 ? Array.from({ length: size }, (_, k) => must.map((m) => (m ? `switch ${k + 1}` : "pass")).join(", ")) : [];
          const judge = new CloneJudge(engine, battle, seat);
          const hash = requestHash(JSON.parse(JSON.stringify(side.activeRequest)) as never);
          forced[seat] = { holder: holderOf((side.active as LiveMon[])[must.indexOf(true)]), verdicts: new Map(asked.length === 0 ? [] : judge.judge(hash, asked).map((v) => [v.choice, v.legal])) };
        }
        // The switches still in the engine's own queue. Never an input of a list: it says here which sides have one waiting.
        const queued = (battle.queue.list as { choice: string; pokemon?: { side: { id: Seat }; position: number } }[]).flatMap((a) => (a.choice === "switch" && a.pokemon !== undefined ? [{ seat: a.pokemon.side.id, slot: a.pokemon.position }] : []));
        const moves = SEATS.filter((_, i) => battle.ended !== true && (battle.sides[i].activeRequest as { active?: unknown } | null)?.active !== undefined);
        live.push({ moves, queued, forced });
      },
    },
  );
  const trace = readBattleTrace(JSON.parse(JSON.stringify(raw)));
  const steps = trace.steps;
  const cases: WaitingCase[] = [];
  const turn: string[] = ["", ""];
  const lines: string[][] = [[], []];
  const quiet = { knocked_out: 0, eject_button: 0, red_card: 0 };
  const items = new Map(SEATS.flatMap((seat) => teams[seat].map((m) => [`${seat}: ${m.name}`, m.item])));
  for (const [i, step] of steps.entries()) {
    // The switches of the turn's own choices that this step already shows.
    for (const seat of SEATS) {
      const both = step.actions.some((a) => a.kind === "choice" && a.seat === seat && parts(a.choice).length === 2 && parts(a.choice).every(isSwitch));
      if (!both) continue;
      const first = step.channels[seat].findIndex((l) => l.startsWith(`|switch|${seat}`));
      const second = step.channels[seat].findIndex((l, k) => k > first && l.startsWith(`|switch|${seat}`));
      // Hurt while the partner's switch still waited, and the engine went on to that switch without asking.
      if (first < 0 || second < 0) continue;
      for (const hurt of hurtByHazard(step.channels[seat].slice(first, second))) {
        if (!hurt.name.startsWith(seat)) continue;
        if (hurt.fainted) quiet.knocked_out += 1;
        else if (items.get(hurt.name) === "Eject Button") quiet.eject_button += 1;
        else if (items.get(hurt.name) === "Red Card") quiet.red_card += 1;
      }
    }
    for (const [k, seat] of SEATS.entries()) {
      // The answer to the turn's move request, and the own lines of the turn up to this request.
      for (const a of step.actions) if (a.kind === "choice" && a.seat === seat && live[i - 1]?.moves.includes(seat) === true) turn[k] = a.choice;
      for (const line of step.channels[seat]) lines[k] = line.startsWith("|turn|") ? [] : [...(lines[k] as string[]), line];
      const request = step.requests[seat].at(-1);
      const forced = live[i]?.forced[seat];
      if (request?.mask === undefined || forced === null || forced === undefined || forced.verdicts.size === 0) continue;
      const own = lines[k] as string[];
      const place = (slot: number): string => `${seat}${"ab"[slot] as string}: `;
      const queued = (live[i]?.queued ?? []).filter((q) => q.seat === seat).map((q) => q.slot);
      const chosen = parts(turn[k] as string).flatMap((p, slot) => (isSwitch(p) ? [{ slot, target: Number(p.slice(7)) }] : []));
      const waits = chosen.filter((c) => queued.includes(c.slot));
      const cancelled = chosen.filter((c) => !queued.includes(c.slot) && !own.some((l) => l.startsWith(`|switch|${place(c.slot)}`) || l.startsWith(`|drag|${place(c.slot)}`)));
      const accepted = [...forced.verdicts].filter(([, ok]) => ok).map(([choice]) => choice);
      const names = (choice: string, from: typeof chosen): boolean => from.some((c) => parts(choice).includes(`switch ${c.target}`));
      const kind = waits.length > 0 ? "waits" : cancelled.length > 0 ? "cancelled" : "plain";
      cases.push({
        kind,
        commander: own.some((l) => l.startsWith(`|-activate|${seat}`) && l.includes("|ability: Commander|")),
        events: EVENTS.filter(([, seen]) => own.some((l) => seen.test(l))).map(([name]) => name),
        step: i,
        seat,
        holder: forced.holder,
        both: live[i]?.queued.some((q) => q.seat === foe(seat)) === true,
        waiting: (kind === "waits" ? waits : cancelled).map((c) => c.target),
        accepted,
        wrong: kind === "waits" ? [...forced.verdicts.keys()].filter((c) => accepted.includes(c) || names(c, waits)) : accepted.filter((c) => !names(c, cancelled)),
      });
    }
  }
  return { trace, cases, quiet };
}

export type ListVerdict = "equal" | "waiting_slot" | "other" | "not_reached";

/** What a backend's list said at each case of a battle, and whether the whole battle was equal. */
export function listsOf(backend: BattleBackend, battle: AimedBattle): { equal: boolean; verdicts: ListVerdict[] } {
  const masks: Record<Seat, MaskEntry[] | undefined>[] = [];
  const keep = (output: { requests: Record<Seat, { mask?: MaskEntry[] }[]> }): void => {
    masks.push({ p1: output.requests.p1.at(-1)?.mask, p2: output.requests.p2.at(-1)?.mask });
  };
  const watched: BattleBackend = {
    ...backend,
    start: (batch) => backend.start(batch).map((r) => (r.ok && keep(r.result.output), r)),
    step: (batch) => backend.step(batch).map((r) => (r.ok && keep(r.result), r)),
    release: (handles) => backend.release(handles),
  };
  const [result] = compareBattles(watched, [battle.trace], 1);
  const same = (a: readonly string[], b: readonly string[]): boolean => a.length === b.length && a.every((c, i) => c === b[i]);
  // A battle that differed before a case never came to its list, or came to it in another state.
  const until = result?.difference === null ? Infinity : (result?.difference?.step ?? -1);
  const verdicts = battle.cases.map((c): ListVerdict => {
    const list = masks[c.step]?.[c.seat]?.map((m) => m.choice);
    if (list === undefined || c.step > until || (c.step === until && result?.difference?.kind !== "mask")) return "not_reached";
    if (same(list, c.accepted)) return "equal";
    return c.kind !== "plain" && same(list, c.wrong) ? "waiting_slot" : "other";
  });
  return { equal: result?.difference === null, verdicts };
}
