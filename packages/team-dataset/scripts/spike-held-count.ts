/* eslint-disable */
// Throwaway: the held facts against the engine's state at every request of scripted games, both seats. DATASET, FORMAT (closed|open), SHARD OF COUNT.
import { readFileSync } from "node:fs";
import { createHeldFacts } from "../../public-state/src/held-facts.ts";
import { heldFactsData } from "../../showdown-bridge/src/held-facts-data.ts";
import { loadEngine } from "../../showdown-bridge/src/engine.ts";
import { loadRulesSnapshot } from "../../showdown-bridge/src/index.ts";
import { runBattle } from "../../showdown-bridge/src/runner.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { FRESH_MIXES, freshSpec } from "../src/differential-battle.ts";
const [SHARD, OF, COUNT] = process.argv.slice(2, 5).map(Number) as [number, number, number];
const active = JSON.parse(readFileSync("config/regulation/active.json", "utf8"));
const GAME = process.env.FORMAT === "open" ? active.open_format_id : active.format_id;
const engine = loadEngine(); const snapshot = loadRulesSnapshot(engine.commit); const data = heldFactsData(engine, GAME);
let stream: any = null; class Spy extends (engine.sim.BattleStream as any) { constructor() { super(); stream = this; } }
const spied = { ...engine, sim: { ...engine.sim, BattleStream: Spy } } as any;
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GAME).mod) as any;
const pool = armPoolDetail(engine, process.env.DATASET as string).pool; const id = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
const st: Record<string, number> = {}, games: Record<string, Set<number>> = {}, ex: string[] = []; let game = 0; 
const EVENTS: [string, RegExp][] = [["stealeat", /\[from\] stealeat/], ["symbiosis", /ability: Symbiosis/], ["fling", /\[from\] move: Fling/], ["trick", /-activate\|.*move: (Trick|Switcheroo)/], ["theft", /-item\|.*\[from\] (move: (Thief|Covet)|ability: (Magician|Pickpocket))/], ["eaten", /-enditem\|.*\[eat\]/], ["cud chew", /ability: Cud Chew/], ["harvest or recycle", /-item\|.*(Harvest|Recycle)/], ["mummy, spirit", /\[ability\]/], ["skill swap", /-activate\|.*Skill Swap/], ["set by a move", /-ability\|.*\[from\] move:/], ["trace", /-ability\|.*\[from\] ability: Trace/], ["mega", /^\|-mega\|/], ["transform", /^\|-transform\|/], ["a called move", /^\|move\|.*\[from\] (move|ability): /], ["struggle", /^\|move\|[^|]*\|Struggle\|/], ["illusion ends", /^\|replace\|/]];
const add = (k: string, note = "") => { st[k] = (st[k] ?? 0) + 1; (games[k] ??= new Set()).add(game); if (note && games[k]!.size <= 6 && !ex.some((x) => x.startsWith(`${k} @${game} `))) ex.push(`${k} @${game} ${note}`); };
for (let i = SHARD; i < COUNT; i += OF) {
  game = i; const spec = freshSpec(process.env.SEED ?? "reader-gap-1", pool, i, GAME, 100, FRESH_MIXES) as any; const planted = i % 100 === 0;
  const wrap = (player: "p1" | "p2") => { const t = createHeldFacts(player, data); let fed = 0, seenAt = 0; const tainted = new Set<string>(); let last: string[] = [];
    return Object.assign((request: any, ctx: any) => {
      const lines = ctx.channel as string[]; for (; fed < lines.length; fed++) { try { t.feed(lines[fed]!); } catch (e) { add("refused", String(e)); } } for (const l of lines.slice(seenAt, lines.length)) { for (const [k, at] of EVENTS) if (at.test(l)) add(`line ${k}`); } seenAt = lines.length; last = lines;
      const side = stream.battle.sides[player === "p1" ? 1 : 0]; add("requests"); for (const q of side.pokemon) if (q.illusion) tainted.add(q.illusion.name);
      if (side.pokemon.some((p: any) => p.illusion)) { add("disguised, skipped"); return spec.actors[player](request, ctx); }
      const said = t.snapshot();
      for (const p of side.pokemon) if (p.isActive && !p.fainted && !said.some((o) => !o.phantom && o.position === "ab"[p.position])) add("an active foe without facts", p.name);
      for (const one of said) {
        const real = side.pokemon.find((p: any) => p.name === one.name) ?? side.pokemon.find((p: any) => dex.species.get(p.set.species).baseSpecies === one.name);
        if (one.phantom) { add("phantom"); continue; } if (tainted.has(one.name)) { add("a name a disguised one was seen under, skipped"); continue; } if (!real) { add("no such foe", one.name); continue; } if (real.fainted) continue;
        const at = real.isActive ? "active" : "bench"; add(`foes, ${at}`);
        const see = (what: string, known: boolean, fact: string | null, truth: string) => { if (!known) return add(`${what} ${at}: unknown`); add(`${what} ${at}: known`); if ((fact ?? "") !== truth) add(`WRONG ${what} ${at}`, `${player} ${one.name}: ${fact} for ${truth} | ${last.filter((l) => l.includes(`: ${real.name}`) && !l.startsWith("|request")).slice(-6).join(" ; ")}`); };
        see("item", one.item_known, one.item, real.item); see("ability", one.ability !== null, one.ability, real.ability);
        see("own item", one.own_item !== null, one.own_item, id(real.set.item)); see("own ability", one.own_ability !== null, one.own_ability, id(real.set.ability));
        for (const m of one.own_moves) { add("own moves: known"); if (!real.set.moves.map(id).includes(m)) add("WRONG own move", `${player} ${one.name}: ${m}`); }
        if (one.ability_borrowed) add(`borrowed ${at}`); else if (real.ability !== id(real.species.isMega ? real.species.abilities["0"] : real.set.ability)) add("WRONG not borrowed", `${player} ${one.name}: ${real.ability}`);
        if (one.item_lost && real.item !== "") add("WRONG lost flag", one.name);
        if (one.position !== (real.isActive ? "ab"[real.position] : null)) add("WRONG position", `${one.name} ${one.position}`);
        if (planted && one.item_known && one.item !== "oranberry") { add("PLANTED tried"); if ("oranberry" !== real.item) add("PLANTED seen"); }
      }
      return spec.actors[player](request, ctx); }, spec.actors[player]); };
  await runBattle({ engine: spied, formatId: GAME, seed: spec.seed, teams: spec.teams, actors: { p1: wrap("p1"), p2: wrap("p2") }, maxTurns: 100, snapshot } as any);
}
console.log("RESULT " + JSON.stringify({ format: GAME, counts: st, games: Object.fromEntries(Object.entries(games).map(([k, v]) => [k, v.size])) }));
for (const x of ex.filter((x) => !x.startsWith("PLANTED"))) console.log("EX " + x.slice(0, 700)); process.exit(Object.keys(st).some((k) => k.startsWith("WRONG") || k === "refused" || k === "no such foe" || k === "an active foe without facts") || st["PLANTED tried"] !== st["PLANTED seen"] ? 1 : 0);
