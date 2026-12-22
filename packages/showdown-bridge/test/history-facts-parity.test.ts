/* eslint-disable @typescript-eslint/no-explicit-any */
import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { HistoryFactsError, HistoryFactsReader, type HistoryFacts, type HistoryFactsData, type PokemonHistory } from "@areneon/public-state";
import { GOLDEN_DIR, goldenBattle } from "../src/golden.ts";
import { goldenHistoryFactsData } from "../src/history-facts-data.ts";
import { type Engine, loadEngine } from "../src/index.ts";
import { loadRandomCorpus, pendingFirstActor, playRandomBattle, type RandomBattleFile } from "../src/random-corpus.ts";
import { sweepSpecs } from "../src/random-sweep.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import type { Actor } from "../src/runner.ts";

// ADR-022 erratum E-22.5.2, slice H1, the required parity test. Every committed battle is replayed on the pinned
// engine with a test-only spy on the live battle (as `world-writers-live.test.ts` does): at every request of
// both seats the history facts of that seat's own channel are compared with the engine's own fields, for both
// sides' Pokemon. A fact marked `unknown` (Illusion) is skipped and counted; a refusal is counted. The
// negative control shifts one fact by one and must be seen.

let engine: Engine;
let data: HistoryFactsData;
beforeAll(() => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  data = goldenHistoryFactsData();
});

const FORMAT_DIR = GOLDEN_DIR;
/** `ARENEON_HISTORY_PARITY_MAX` limits the battles of each corpus (local runs on a shared machine); CI runs them all. */
const MAX = Number(process.env.ARENEON_HISTORY_PARITY_MAX ?? "100000");
/** `ARENEON_HISTORY_PARITY_SKIP`: a comma list of corpora to leave out locally. */
const SKIP = new Set((process.env.ARENEON_HISTORY_PARITY_SKIP ?? "").split(",").filter((s) => s !== ""));

const exercised = new Map<string, number>();
const hit = (what: string, when = true): void => {
  if (when) exercised.set(what, (exercised.get(what) ?? 0) + 1);
};
const refusals = new Map<string, number>();
let requestsChecked = 0;
let unknownSkipped = 0;
/** Set in the sweep over fresh battles: a volatile the facts hold and the engine does not is a difference. */
let strictVolatiles = false;

type Diff = string;

/** The engine's volatile for an id the lines print under another name (reviewed pairs, each with its reason: `config/sweep/volatile-aliases.json`). */
const VOLATILE_ALIASES = new Map<string, string[]>();
for (const alias of (JSON.parse(readFileSync(new URL("../../../config/sweep/volatile-aliases.json", import.meta.url), "utf8")) as { aliases: unknown }).aliases as { printed: string; engine: string }[]) {
  VOLATILE_ALIASES.set(alias.printed, [...(VOLATILE_ALIASES.get(alias.printed) ?? []), alias.engine]);
}

/** What the engine's `attackedBy` says about this turn's attackers, as positions seen from the viewer: counted hits only (a numeric damage value). */
function engineAttackers(p: any, viewerSide: string): string[] {
  return p.attackedBy
    .filter((a: any) => a.thisTurn && typeof a.damageValue === "number")
    .map((a: any) => `${String(a.slot).slice(0, 2) === viewerSide ? "own" : "opponent"}:${String(a.slot).slice(2)}`)
    .sort();
}

/** Compares the facts with the live battle; returns the differences. */
export function compare(facts: HistoryFacts, live: any, viewer: "p1" | "p2", where: string): Diff[] {
  const diffs: Diff[] = [];
  const check = (what: string, fact: unknown, engineValue: unknown): void => {
    if ((fact === null && engineValue !== null && /(attackers_this_turn|last_move_failed|ate_berry)$/.test(what)) || fact === "unsettled") {
      // a fact the lines cannot settle is null, never guessed
      hit(`unsettled ${what.split(" ").at(-1)}`);
      return;
    }
    hit(`compared ${what.split(" ").at(-1)}`);
    if (JSON.stringify(fact) !== JSON.stringify(engineValue)) diffs.push(`${where}: ${what}: fact ${JSON.stringify(fact)} engine ${JSON.stringify(engineValue)}`);
  };
  check("field_last_move", facts.field_last_move, live.lastMove?.id ?? null);
  const seat = viewer === "p1" ? 0 : 1;
  for (const [label, sideIndex] of [["own", seat], ["opponent", 1 - seat]] as const) {
    const side = facts[label];
    const liveSide = live.sides[sideIndex];
    check(`${label} total_fainted`, side.total_fainted, liveSide.totalFainted);
    for (const [letter, entry] of Object.entries(side.active)) {
      const index = letter.charCodeAt(0) - 97;
      const p = liveSide.active[index];
      const at = `${label}:${letter} ${entry?.name}`;
      if (entry === null || p === null || p === undefined || p.fainted) continue;
      if (entry.unknown) {
        unknownSkipped += 1;
        continue;
      }
      const f = entry as Extract<PokemonHistory, { unknown: false }>;
      check(`${at} move_actions`, f.move_actions, p.activeMoveActions);
      check(`${at} stall_counter`, f.stall_counter, p.volatiles.stall?.counter ?? null);
      check(`${at} times_attacked`, f.times_attacked, p.timesAttacked);
      // A hit at 1 HP under Endure has damage 0: the engine's damage step sets `hurtThisTurn` only for a damage other than 0, and the
      // damage line still comes (see `config/sweep/explained-classes.json`). The difference is kept, tagged, for the sweep to count.
      const endureAtOne = p.hp === 1 && p.lastMove?.id === "endure" && !p.hurtThisTurn;
      const before = diffs.length;
      check(`${at} hurt_this_turn`, f.hurt_this_turn, p.hurtThisTurn !== null && p.hurtThisTurn !== undefined);
      if (endureAtOne && diffs.length > before) diffs[diffs.length - 1] += " [explained: endure-at-one-hp]";
      check(`${at} attackers_this_turn`, f.attackers_this_turn, engineAttackers(p, viewer));
      check(`${at} last_move_failed`, f.last_move_failed, p.moveLastTurnResult === false);
      check(`${at} stats_raised_this_turn`, f.stats_raised_this_turn, !!p.statsRaisedThisTurn);
      check(`${at} stats_lowered_this_turn`, f.stats_lowered_this_turn, !!p.statsLoweredThisTurn);
      if (label === "own") check(`${at} moves_used`, f.moves_used, p.moveSlots.filter((m: any) => m.used).map((m: any) => m.id).sort());
      else expect(f.moves_used, "an opponent's moves_used is not known").toBeNull();
      for (const id of Object.keys(f.volatile_started)) {
        const v = p.volatiles[id];
        if (v === undefined) {
          // A volatile the facts hold and the engine does not (an ended one the lines named differently): compared in the sweep only, where
          // the id is looked up as the engine names it (the id itself, without a number, without a stat suffix) and an ability's own state is left out.
          const candidates = [id, id.replace(/\d+$/, ""), id.replace(/(atk|def|spa|spd|spe)$/, ""), ...(VOLATILE_ALIASES.get(id.replace(/\d+$/, "")) ?? [])];
          const ownAbility = [p.ability, p.baseAbility].some((a: unknown) => String(a) === id);
          if (strictVolatiles && !ownAbility && !candidates.some((c) => p.volatiles[c] !== undefined)) diffs.push(`${where}: ${at} volatile_started ${id}: in the facts, not in the engine`);
          continue;
        }
        hit("volatile_started present");
      }
    }
    // Until its `|replace|` an Illusion shows another Pokemon's name: the roster facts are attributed to the Pokemon shown (as every reader's are), not to the one that holds the item.
    const disguised = liveSide.pokemon.some((m: any) => m.illusion);
    if (disguised) hit("roster facts skipped under an Illusion");
    for (const [name, roster] of disguised ? [] : Object.entries(side.roster)) {
      const p = liveSide.pokemon.find((m: any) => m.name === name);
      if (p === undefined || roster.ate_berry === null) continue;
      check(`${label} ${name} ate_berry`, roster.ate_berry, !!p.ateBerry);
      check(`${label} ${name} last_item`, roster.last_item, p.lastItem === "" || p.lastItem === undefined ? null : p.lastItem);
    }
    for (const slotId of data.slot_conditions.map((c) => c.id)) {
      for (let index = 0; index < liveSide.slotConditions.length; index++) {
        const letter = String.fromCharCode(97 + index);
        check(`${label}:${letter} pending ${slotId}`, side.pending_slot[letter]?.[slotId] !== undefined, !!liveSide.slotConditions[index][slotId]);
      }
    }
  }
  return diffs;
}

/**
 * The tag of a known class (`config/sweep/explained-classes.json`) for a difference whose cause the channel shows. A tag is only given when the lines
 * that cause it are there: a difference of the same shape without them stays untagged and fails the sweep.
 */
const idOf = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
/** The lines since the Pokemon last came in (a `switch`, `drag` or `replace`): a count of its own actions lives as long as it stays. */
const sinceEntry = (lines: readonly string[], name: string): readonly string[] => {
  const slots = new Map<string, string>();
  let entry = 0;
  lines.forEach((l, i) => {
    const m = /^\|(?:switch|drag|replace)\|(p\d[a-c]): ([^|]+)\|/.exec(l);
    if (m === null) return;
    // a switch line that names the Pokemon already in the slot is a reprint (a status change), not an entry
    if (slots.get(m[1] as string) !== m[2] && m[2] === name) entry = i;
    slots.set(m[1] as string, m[2] as string);
  });
  return lines.slice(entry);
};
/** A `|move|MON|MOVE||[still]` directly followed by that Pokemon's `-fail`: the mover of each such pair. */
const stillFails = (lines: readonly string[]): { mover: string; at: number }[] =>
  lines.flatMap((l, i) => {
    const mover = /^\|move\|([^|]+)\|[^|]+\|\|\[still\]$/.exec(l)?.[1];
    return mover !== undefined && ((lines[i + 1] ?? "") === `|-fail|${mover}` || (lines[i + 1] ?? "").startsWith(`|-fail|${mover}|`)) ? [{ mover, at: i }] : [];
  });

export function explainedBy(diff: string, lines: readonly string[]): string {
  const named = /: (?:own|opponent)(?::[a-z])? ([^ ]+) /.exec(diff)?.[1];
  if (/ (?:move_actions|moves_used): fact /.test(diff)) {
    // the named Pokemon's own `[still]` move, failed, while it has been in
    const stay = named === undefined ? [] : sinceEntry(lines, named);
    const pair = named !== undefined && stillFails(stay).some((f) => f.mover.endsWith(`: ${named}`));
    if (pair) return " [explained: unknown-still-then-fail]";
    // a sleeping Pokemon's move the engine lets run (Snore, Sleep Talk) prints `|cant|MON|slp` and then (a forme change may come between) its `|move|`: two lines, one action
    const asleep = stay.some((l, i) => /^\|cant\|[^|]+\|slp$/.test(l) && stay.slice(i + 1, i + 3).some((m) => m.startsWith(`|move|${l.split("|")[2]}|`)) && l.split("|")[2]?.endsWith(`: ${named}`) === true);
    return asleep ? " [explained: sleep-usable-move-after-cant]" : "";
  }
  if (diff.includes(": field_last_move: fact ")) {
    // the field's last move is a failed `[still]` move (the Pokemon whose move it is, is that one)
    const last = lines.findLastIndex((l) => l.startsWith("|move|"));
    return last >= 0 && stillFails(lines).some((f) => f.at === last) ? " [explained: unknown-still-then-fail]" : "";
  }
  const slot = /: \S+ pending ([a-z]+): fact false engine true$/.exec(diff)?.[1];
  if (slot !== undefined) {
    // a slot move called by another move: its `|move|` line carries `[from]move:`
    const called = lines.some((l) => l.startsWith("|move|") && idOf(l.split("|")[3] ?? "") === slot && /\[from\] ?move: /.test(l));
    return called ? " [explained: slot-move-called-by-another-move]" : "";
  }
  const flung = /: (?:own|opponent)(?::[a-z])? ([^ ]+) last_item: fact "([a-z0-9]+)" engine null$/.exec(diff);
  if (flung !== null && !lines.some((l) => l.includes("ability: Cud Chew"))) {
    // the Pokemon's own item thrown by Fling, and the item is a Mega stone
    const [, who, item] = flung as unknown as [string, string, string];
    const stone = (engine.sim as any).Dex.items.get(item).megaStone !== undefined;
    const thrown = lines.some((l) => l.startsWith("|-enditem|") && l.includes(`: ${who}|`) && idOf(l.split("|")[3] ?? "") === item && l.includes("[from] move: Fling"));
    return stone && thrown ? " [explained: unknown-fling-of-a-mega-stone]" : "";
  }
  const name = /: (?:own|opponent)(?::[a-z])? ([^ ]+) (?:last_item|ate_berry)\b/.exec(diff)?.[1];
  if (name === undefined) return "";
  const at = (l: string): boolean => l.includes(`: ${name}|`);
  if (diff.includes("last_item: fact") && diff.endsWith("engine null")) {
    // a second eat by Cud Chew: the `-activate` of the ability comes right before the eat
    const cud = lines.some((l, i) => at(l) && l.startsWith("|-enditem|") && l.includes("[eat]") && (lines[i - 1] ?? "").includes("ability: Cud Chew") && at(lines[i - 1] as string));
    return cud ? " [explained: cud-chew-last-item]" : "";
  }
  if (diff.includes("ate_berry: fact true engine false")) {
    // a thrown berry whose action has an ability's `-activate` on the Pokemon before the item's end
    const blocked = lines.some((l, i) => {
      if (!at(l) || !l.startsWith("|-activate|") || !l.includes("|ability: ")) return false;
      const action = lines.slice(0, i).findLastIndex((m) => m.startsWith("|move|"));
      return action >= 0 && (lines[action] as string).includes("|Fling|") && lines.slice(i, i + 3).some((m) => m.includes("[from] move: Fling"));
    });
    return blocked ? " [explained: thrown-berry-blocked-by-ability]" : "";
  }
  return "";
}

function note(facts: HistoryFacts): void {
  for (const side of [facts.own, facts.opponent]) {
    hit("total_fainted >= 2", side.total_fainted >= 2);
    for (const a of Object.values(side.active)) {
      if (a === null || a.unknown) continue;
      hit("move_actions >= 3", a.move_actions >= 3);
      hit("stall_counter", a.stall_counter !== null);
      hit("stall_counter > 3", (a.stall_counter ?? 0) > 3);
      hit("times_attacked >= 1", a.times_attacked >= 1);
      hit("times_attacked >= 3", a.times_attacked >= 3);
      hit("hurt_this_turn", a.hurt_this_turn);
      hit("attackers_this_turn", (a.attackers_this_turn?.length ?? 0) > 0);
      hit("last_move_failed", a.last_move_failed === true);
      hit("stats_raised_this_turn", a.stats_raised_this_turn);
      hit("stats_lowered_this_turn", a.stats_lowered_this_turn);
      hit("moves_used", (a.moves_used?.length ?? 0) > 0);
      hit("volatile_started", Object.keys(a.volatile_started).length > 0);
    }
    hit("ate_berry", Object.values(side.roster).some((r) => r.ate_berry === true));
    hit("last_item", Object.values(side.roster).some((r) => r.last_item !== null));
    hit("pending_slot", Object.keys(side.pending_slot).length > 0);
  }
  hit("field_last_move", facts.field_last_move !== null);
}

interface Spec extends RandomBattleFile {
  actors?: Record<"p1" | "p2", "random-legal" | "pending-first">;
}

/** Replays one battle and compares every request of both seats; `mutate` lets the negative control shift a fact. */
async function replay(spec: Spec, mutate?: (facts: HistoryFacts) => void): Promise<Diff[]> {
  let captured: any = null;
  const Base = engine.sim.BattleStream as unknown as new () => { battle: unknown };
  const capture = (stream: unknown): void => {
    captured = stream;
  };
  class Spy extends Base {
    constructor() {
      super();
      capture(this);
    }
  }
  const spy: Engine = { ...engine, sim: { ...engine.sim, BattleStream: Spy as never } };
  const readers = { p1: new HistoryFactsReader("p1", data), p2: new HistoryFactsReader("p2", data) };
  const fed = { p1: 0, p2: 0 };
  const diffs: Diff[] = [];
  const actorFor = (seed: number): Actor => {
    const player = spec.actor_seeds.p1 === seed ? "p1" : "p2";
    const kind = spec.actors?.[player] ?? "random-legal";
    const inner = kind === "pending-first" ? pendingFirstActor(seed) : randomLegalActor(seed);
    return (request, ctx) => {
      if (ctx !== undefined && captured?.battle != null) {
        const lines = ctx.channel as readonly string[];
        // the channel ends in the request being answered: facts are read before that line
        for (; fed[player] < lines.length - 1; fed[player]++) readers[player].feed(lines[fed[player]] as string);
        requestsChecked += 1;
        try {
          const facts = readers[player].facts();
          mutate?.(facts);
          note(facts);
          const found = compare(facts, captured.battle, player, `${spec.id}/${player}/turn ${facts.turn}`);
          diffs.push(...found.map((d) => d + explainedBy(d, lines)));
        } catch (error) {
          const code = (error as { code?: string }).code ?? "error";
          refusals.set(code, (refusals.get(code) ?? 0) + 1);
          // in the sweep over fresh battles a refusal of the facts reader is a difference, unless the game holds an Illusion (its `|replace|`)
          if (strictVolatiles && error instanceof HistoryFactsError && !lines.some((l) => l.startsWith("|replace|"))) diffs.push(`${spec.id}/${player}: facts reader refused ${code}`);
        }
      }
      return inner(request, ctx);
    };
  };
  await playRandomBattle(spy, spec, actorFor);
  return diffs;
}

const corpus = (dir: string): Spec[] => {
  const full = join(FORMAT_DIR, dir);
  return existsSync(full) ? (loadRandomCorpus(full) as Spec[]).slice(0, MAX) : [];
};
const single = (dir: string): Spec => JSON.parse(readFileSync(join(FORMAT_DIR, dir, "battle.json"), "utf8")) as Spec;

async function sweep(name: string, specs: Spec[]): Promise<void> {
  if (SKIP.has(name)) return;
  const all: Diff[] = [];
  for (const spec of specs) all.push(...(await replay(spec)));
  if (process.env.ARENEON_HISTORY_PARITY_DUMP !== undefined) appendFileSync(process.env.ARENEON_HISTORY_PARITY_DUMP, all.map((d) => `${name} ${d}\n`).join(""));
  if (all.length > 0) console.log(`${name}: ${all.length} differences, first:\n${all.slice(0, 12).join("\n")}`);
  expect(all, `${name}: facts equal the engine's fields`).toEqual(KNOWN_GAPS[name] ?? []);
}

const KNOWN_GAPS: Record<string, string[]> = {};

describe("history facts equal the live engine's fields at every request of both seats", () => {
  it("random-play corpus", async () => sweep("random", loadRandomCorpus().slice(0, MAX) as Spec[]), 600_000);
  it("unavailable corpus (pending-first play)", async () => sweep("unavailable", corpus("unavailable").map((s) => ({ ...s, actors: { p1: "pending-first", p2: "pending-first" } as const }))), 600_000);
  it("the Illusion, Baton Pass, Fling, revival (a revived Pokemon keeps its attacked count) and side-guard battles", async () => sweep("special", ["illusion", "baton-pass", "baton-pass-volatiles", "fling", "revival", "revival-attacked", "side-guard"].filter((d) => existsSync(join(FORMAT_DIR, d, "battle.json"))).map(single)), 600_000);
  it("the targeted fidelity corpus", async () => sweep("fidelity", corpus("search-fidelity")), 3_600_000);
  it("the Transform battle (a recorded game with no seeds: its channels give facts with no refusal, Transform's copy of timesAttacked included)", () => {
    const b = single("transform");
    for (const player of ["p1", "p2"] as const) {
      const reader = new HistoryFactsReader(player, data);
      for (const line of b.channels[player].lines) reader.feed(line);
      const facts = reader.facts();
      note(facts);
      hit("transform channel read", Object.values(facts.own.active).concat(Object.values(facts.opponent.active)).some((a) => a !== null));
    }
    expect(exercised.get("transform channel read")).toBeGreaterThan(0);
  });

  it("the golden battle", async () => {
    if (SKIP.has("golden")) return;
    const record = await goldenBattle(engine);
    // the golden battle's own channels: facts are computed and checked for refusals only (its actors are not the random ones the spy replays)
    for (const player of ["p1", "p2"] as const) {
      const reader = new HistoryFactsReader(player, data);
      for (const line of record.channels[player]) reader.feed(line);
      expect(() => reader.facts()).not.toThrow();
    }
  }, 60_000);

  it("compared many facts, and exercised the states the facts exist for", () => {
    console.log(`history-facts parity: ${requestsChecked} requests, refusals ${JSON.stringify([...refusals])}, unknown skipped ${unknownSkipped}; exercised ${JSON.stringify([...exercised])}`);
    if (process.env.ARENEON_HISTORY_PARITY_DUMP !== undefined) appendFileSync(`${process.env.ARENEON_HISTORY_PARITY_DUMP}.stats`, `${requestsChecked} requests; refusals ${JSON.stringify([...refusals])}; ${JSON.stringify([...exercised])}\n`);
    if (SKIP.size > 0 || MAX < 100000) return;
    expect(requestsChecked).toBeGreaterThan(2000);
    for (const what of ["move_actions >= 3", "stall_counter", "times_attacked >= 1", "hurt_this_turn", "attackers_this_turn", "last_move_failed", "stats_raised_this_turn", "stats_lowered_this_turn", "moves_used", "ate_berry", "last_item", "total_fainted >= 2", "field_last_move"]) {
      expect(exercised.get(what) ?? 0, what).toBeGreaterThan(0);
    }
  });

  // The sweep over fresh random battles (CI: `.github/workflows/sweep-random.yml`): `ARENEON_SWEEP_FROM` and `ARENEON_SWEEP_COUNT` name its range.
  // The differences are written to `ARENEON_SWEEP_OUT` (one line each) and the test fails on any.
  it.skipIf(process.env.ARENEON_SWEEP_COUNT === undefined)("fresh random battles: the facts equal the engine's fields at every request", async () => {
    strictVolatiles = true;
    const from = Number(process.env.ARENEON_SWEEP_FROM ?? "0");
    const all: Diff[] = [];
    for (const spec of sweepSpecs(engine, from, Number(process.env.ARENEON_SWEEP_COUNT))) all.push(...(await replay(spec as Spec)));
    strictVolatiles = false;
    if (process.env.ARENEON_SWEEP_OUT !== undefined) appendFileSync(process.env.ARENEON_SWEEP_OUT, all.map((d) => `facts ${d}\n`).join(""));
    console.log(`sweep ${from}+${process.env.ARENEON_SWEEP_COUNT}: ${all.length} differences, first:\n${all.slice(0, 20).join("\n")}`);
    // with an output file the merge job reads the differences and decides (`scripts/sweep_explained.py`)
    if (process.env.ARENEON_SWEEP_OUT === undefined) expect(all).toEqual([]);
  }, 7_200_000);

  it("has teeth: one fact computed off by one is seen", async () => {
    if (SKIP.size > 0) return;
    const spec = loadRandomCorpus()[0] as Spec;
    const diffs = await replay(spec, (facts) => {
      for (const a of Object.values(facts.own.active)) if (a !== null && !a.unknown) a.times_attacked += 1;
    });
    expect(diffs.length).toBeGreaterThan(0);
    expect(diffs.some((d) => d.includes("times_attacked"))).toBe(true);
  }, 120_000);
});
