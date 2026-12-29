/* eslint-disable */
// Throwaway: what the damage rows and the sheet block read of a foe's item and ability, against the engine's state, at every request of scripted games.
// DATASET, FORMAT (closed|open), SEED, OUT (the channels and the truth for the Python reducer). Arguments: SHARD OF COUNT.
import { closeSync, openSync, readFileSync, writeSync } from "node:fs";
import { slotEvidence } from "../../opponent-model/src/evidence.ts";
import { interpretChannel, setFactsSide } from "../../public-state/src/index.ts";
import { loadEngine } from "../../showdown-bridge/src/engine.ts";
import { loadRulesSnapshot } from "../../showdown-bridge/src/index.ts";
import { runBattle } from "../../showdown-bridge/src/runner.ts";
import { engineSheetOf, revealedOnlySheet } from "../../showdown-bridge/src/sheet-builders.ts";
import { abilityToDeclare, givenAbility, heldFactsNow, shownFoe } from "../../showdown-bridge/src/shown-state.ts";
import { FRESH_MIXES, freshSpec } from "../src/differential-battle.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
const [SHARD, OF, COUNT] = process.argv.slice(2, 5).map(Number) as [number, number, number];
const active = JSON.parse(readFileSync("config/regulation/active.json", "utf8"));
const OPEN = process.env.FORMAT === "open", GAME = OPEN ? active.open_format_id : active.format_id, SEED = process.env.SEED as string;
const engine = loadEngine(), snapshot = loadRulesSnapshot(engine.commit);
let stream: any = null; class Spy extends (engine.sim.BattleStream as any) { constructor() { super(); stream = this; } }
const spied = { ...engine, sim: { ...engine.sim, BattleStream: Spy } } as any;
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GAME).mod) as any;
const pool = armPoolDetail(engine, process.env.DATASET as string).pool; const id = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
const file = openSync(process.env.OUT as string, "w");
const st: Record<string, number> = {}, planted: Record<string, number> = {}, ex: string[] = []; let game = 0, seat = "", into = st;
const add = (k: string, note = "") => { into[k] = (into[k] ?? 0) + 1; if (note && into === st && st[k]! <= 5) ex.push(`${k} @${game}${seat} ${note}`); };
/** The planted fault: the lines about foes name another ability and another item than the engine printed. */
const fault = (lines: string[], player: string): string[] => { const foe = player === "p1" ? "p2" : "p1"; const A = (x: string) => (x === "Intimidate" ? "Pressure" : "Intimidate"), I = (x: string) => (x === "Sitrus Berry" ? "Leftovers" : "Sitrus Berry");
  return lines.map((l) => { const p = l.split("|"); if (!p[2]?.startsWith(foe)) return l; if (p[1] === "-ability" && p[3]) p[3] = A(p[3]); if (p[1] === "-enditem" && p[3]) p[3] = I(p[3]);
    return p.map((x) => (l.includes("[of] ") ? x : x.replace(/^\[from\] item: (.*)$/, (_, n) => `[from] item: ${I(n)}`).replace(/^\[from\] ability: (.*)$/, (_, n) => `[from] ability: ${A(n)}`))).join("|"); }); };
/** One known fact against the truth. */
const see = (what: string, known: boolean, fact: string | null | undefined, truth: string, who: string) => {
  if (!known) return add(`${what}: unknown`);
  add(`${what}: known`);
  if ((fact ?? "") !== truth) add(`WRONG ${what}`, `${who}: ${fact} for ${truth || "none"}`);
};
for (let i = SHARD; i < COUNT; i += OF) {
  game = i; const spec = freshSpec(SEED, pool, i, GAME, 100, FRESH_MIXES) as any;
  const seats: any = { p1: { cuts: [], lines: [], tainted: new Set<string>() }, p2: { cuts: [], lines: [], tainted: new Set<string>() } };
  const wrap = (player: "p1" | "p2") => Object.assign((request: any, ctx: any) => {
    const side = stream.battle.sides[player === "p1" ? 1 : 0], mine = seats[player]; mine.lines = ctx.channel;
    for (const q of side.pokemon) if (q.illusion) mine.tainted.add(q.illusion.name);
    // Until a disguise ends the lines speak of the Pokemon it shows; a name it was seen under stays out.
    mine.cuts.push({ end: ctx.channel.length, disguised: side.pokemon.some((p: any) => p.illusion), tainted: [...mine.tainted], foes: side.pokemon.map((p: any) => ({ name: p.name, base: dex.species.get(p.set.species).baseSpecies, form: id(dex.species.get(p.set.species).name), item: p.item, ability: p.ability, own_item: id(p.set.item), own_ability: id(p.set.ability), fainted: p.fainted })).concat(spec.teams[player === "p1" ? "p2" : "p1"].filter((t: any) => !side.pokemon.some((p: any) => p.set.species === t.species)).map((t: any) => ({ name: t.name || dex.species.get(t.species).baseSpecies, base: dex.species.get(t.species).baseSpecies, form: id(dex.species.get(t.species).name), item: id(t.item), ability: id(t.ability), own_item: id(t.item), own_ability: id(t.ability), fainted: false }))) }); // the last ones stayed at home
    return spec.actors[player](request, ctx);
  }, spec.actors[player]);
  await runBattle({ engine: spied, formatId: GAME, seed: spec.seed, teams: spec.teams, actors: { p1: wrap("p1"), p2: wrap("p2") }, maxTurns: 100, snapshot } as any);
  add("games");
  for (const player of ["p1", "p2"] as const) {
    seat = player; const { cuts } = seats[player]; if (cuts.length === 0) continue;
    for (const plant of Math.floor(i / OF) % 25 === 0 ? [false, true] : [false]) {
    const lines = plant ? fault(seats[player].lines, player) : seats[player].lines; into = plant ? planted : st;
    writeSync(file, JSON.stringify({ game, plant, player, team: spec.teams[player], lines, cuts }) + "\n");
    const run = interpretChannel(player, lines);
    for (const cut of cuts) {
      add("requests"); if (cut.disguised) { add("disguised, skipped"); continue; }
      const upto = lines.slice(0, cut.end), state = (run.frames[cut.end] as any).state, flags = run.flags.filter((f) => f.index < cut.end);
      if (run.frames[cut.end]!.index !== cut.end - 1) throw new Error("the frame is not the request's");
      const facts = heldFactsNow(engine, GAME, player, upto), believed = setFactsSide(player, upto, state.opponent);
      let block: any = null; try { block = OPEN ? engineSheetOf(state.opponent, flags) : revealedOnlySheet(believed, flags); add("blocks"); } catch (e) { add(`no block: ${(e as Error).message}`); }
      state.opponent.roster.forEach((mon: any, at: number) => {
        if (mon.phantom) return add("phantom, skipped");
        const real = cut.foes.find((p: any) => p.name === mon.name) ?? cut.foes.find((p: any) => p.form === id(mon.base_species) || id(p.base) === id(mon.base_species));
        if (real === undefined) return add("WRONG no such foe", String(mon.base_species));
        if (cut.tainted.includes(real.name)) return add("a name a disguised one was seen under, skipped");
        const who = real.name, place = mon.active_slot === null ? "bench" : "active";
        if (!real.fainted) {
          const shown = shownFoe(facts, mon);
          see(`rows item, ${place}`, shown.mon.item_known, shown.mon.item, real.item, who);
          see(`rows own ability, ${place}`, shown.own !== null, shown.own, real.own_ability, who);
          // The ability a row declares for the true set: of a Mega form its form's, unless something shows another.
          const given = givenAbility(engine, GAME, mon, real.own_ability);
          if (!mon.ability_suppressed) see(`rows ability, ${place}`, shown.inForce !== null || (mon.mega && !(facts.find((f) => f.name === mon.name)?.ability_borrowed ?? false)), abilityToDeclare(given, shown.inForce, false) ?? given, real.ability, who);
          else add("rows ability: suppressed, skipped");
        }
        const evidence = slotEvidence(believed.roster[at] as any), slot = block?.slots[at];
        see("evidence item", evidence.item !== null, evidence.item, real.own_item, who);
        see("evidence stone", evidence.megaStone !== null, evidence.megaStone, real.own_item, who);
        if (!evidence.mega) see("evidence ability", evidence.ability !== null, evidence.ability, real.own_ability, who);
        if (slot) for (const what of ["item", "ability"] as const) see(`block ${what}`, slot[what].source !== "unknown", slot[what].entries[0]?.id, real[`own_${what}`], who);
      });
    }
    }
    into = st;
  }
}
closeSync(file);
console.log("RESULT " + JSON.stringify({ input: "rows and sheet", format: GAME, seed: SEED, counts: st, planted: Object.fromEntries(Object.entries(planted).filter(([k]) => k.startsWith("WRONG"))) }));
for (const x of ex) console.log("EX " + x.slice(0, 500));
process.exit(Object.keys(st).some((k) => k.startsWith("WRONG")) || !["rows item", "rows ability", "evidence item", "evidence ability", ...(OPEN ? [] : ["block item", "block ability"])].every((k) => Object.keys(planted).some((w) => w.startsWith(`WRONG ${k}`))) ? 1 : 0);
