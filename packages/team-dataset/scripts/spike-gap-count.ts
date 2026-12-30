/* eslint-disable */
// Throwaway: how often a public line has named the item or ability a foe's set was built with, and the belief's evidence still leaves it open.
// Read twice at every request of scripted games: from the shared reader alone (before the held facts) and with the held facts (now).
// DATASET, FORMAT (closed|open), SEED. Arguments: SHARD OF COUNT.
import { readFileSync } from "node:fs";
import { slotEvidence } from "../../opponent-model/src/evidence.ts";
import { interpretChannel, setFactsSide } from "../../public-state/src/index.ts";
import { loadEngine } from "../../showdown-bridge/src/engine.ts";
import { loadRulesSnapshot } from "../../showdown-bridge/src/index.ts";
import { runBattle } from "../../showdown-bridge/src/runner.ts";
import { FRESH_MIXES, freshSpec } from "../src/differential-battle.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
const [SHARD, OF, COUNT] = process.argv.slice(2, 5).map(Number) as [number, number, number];
const active = JSON.parse(readFileSync("config/regulation/active.json", "utf8"));
const GAME = process.env.FORMAT === "open" ? active.open_format_id : active.format_id, SEED = process.env.SEED as string;
const engine = loadEngine(), snapshot = loadRulesSnapshot(engine.commit);
let stream: any = null; class Spy extends (engine.sim.BattleStream as any) { constructor() { super(); stream = this; } }
const spied = { ...engine, sim: { ...engine.sim, BattleStream: Spy } } as any;
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GAME).mod) as any;
const pool = armPoolDetail(engine, process.env.DATASET as string).pool; const id = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
const st: Record<string, number> = {}, ex: Record<string, string[]> = {}; const games: Record<string, Set<number>> = {};
let game = 0, seat = "";
const add = (k: string, note = "") => { st[k] = (st[k] ?? 0) + 1; (games[k] ??= new Set()).add(game); if (note && (ex[k] ??= []).length < 3 && !ex[k]!.some((x) => x.startsWith(`${game}${seat} `))) ex[k]!.push(`${game}${seat} ${note}`); };
/** The words of a line that can name an item or an ability, without what says where it came from. */
const words = (p: string[]) => p.slice(2).filter((x) => !/^(\[of\] )?p[12][a-c]?: /.test(x)).map((x) => id(x.replace(/^\[from\] /, "").replace(/^(ability|item|move): /, "")));
const kindOf = (p: string[]) => `${p[1]}${p.some((x) => x.startsWith("[from] ")) ? " [from]" : ""}${p.some((x) => x.startsWith("[of] ")) ? " [of]" : ""}`;
for (let i = SHARD; i < COUNT; i += OF) {
  game = i; const spec = freshSpec(SEED, pool, i, GAME, 100, FRESH_MIXES) as any;
  const seats: any = { p1: { cuts: [], lines: [], tainted: new Set<string>() }, p2: { cuts: [], lines: [], tainted: new Set<string>() } };
  const wrap = (player: "p1" | "p2") => Object.assign((request: any, ctx: any) => {
    const side = stream.battle.sides[player === "p1" ? 1 : 0], mine = seats[player]; mine.lines = ctx.channel;
    for (const q of side.pokemon) if (q.illusion) mine.tainted.add(q.illusion.name);
    mine.cuts.push({ end: ctx.channel.length, move: request.active !== undefined, disguised: side.pokemon.some((p: any) => p.illusion), tainted: [...mine.tainted] });
    return spec.actors[player](request, ctx);
  }, spec.actors[player]);
  await runBattle({ engine: spied, formatId: GAME, seed: spec.seed, teams: spec.teams, actors: { p1: wrap("p1"), p2: wrap("p2") }, maxTurns: 100, snapshot } as any);
  add("games");
  for (const player of ["p1", "p2"] as const) {
    seat = player; const { cuts, lines } = seats[player] as { cuts: any[]; lines: string[] }; if (cuts.length === 0) continue;
    const foe = player === "p1" ? "p2" : "p1";
    const team = spec.teams[foe].map((t: any) => { const s = dex.species.get(t.species); return { name: t.name || s.baseSpecies, base: id(s.baseSpecies), form: id(s.name), item: id(t.item ?? ""), ability: id(t.ability) }; });
    // The lines that name a foe together with what its set was built with: the first kind of line that did, by foe and field.
    const named = new Map<string, { kind: string; line: string }>(); let read = 0;
    const plant = Math.floor(i / OF) % 25 === 0;
    const run = interpretChannel(player, lines), blind = plant ? lines.map((l) => (l.startsWith("|-ability|") || l.startsWith("|-enditem|") ? "|" : l)) : [];
    for (const cut of cuts) {
      for (; read < cut.end; read++) {
        const l = lines[read] as string; if (!l.startsWith("|") || l.startsWith("|request|") || l.startsWith("|showteam|")) continue;
        const p = l.split("|"), said = new Set(words(p));
        for (const x of p) { if (p[1] === "-enditem" && x.startsWith("[of] ")) continue; // the one that took it, not its holder
          const ref = /^(?:\[of\] )?p([12])[a-c]?: (.*)$/.exec(x); if (ref === null || `p${ref[1]}` !== foe) continue;
          for (const t of team) if (t.name === ref[2]) for (const f of ["item", "ability"] as const) if (t[f] !== "" && said.has(t[f]) && !named.has(`${t.name}/${f}`)) named.set(`${t.name}/${f}`, { kind: kindOf(p), line: l }); }
      }
      add("requests"); if (cut.disguised) { add("disguised, skipped"); continue; }
      const state = (run.frames[cut.end] as any).state; if (run.frames[cut.end]!.index !== cut.end - 1) throw new Error("the frame is not the request's");
      const reads: [string, any][] = [["before", state.opponent], ["now", setFactsSide(player, lines.slice(0, cut.end), state.opponent)]];
      if (plant) reads.push(["PLANTED", setFactsSide(player, blind.slice(0, cut.end), state.opponent)]);
      for (const [when, side] of reads) {
        let gap = false, some = false;
        side.roster.forEach((mon: any) => {
          if (mon.phantom || cut.tainted.includes(mon.name)) return;
          const t = team.find((x: any) => x.name === mon.name); if (t === undefined) return;
          const e = slotEvidence(mon);
          for (const f of ["item", "ability"] as const) {
            if (f === "ability" && e.mega) continue; // as in the first count: a Mega form's ability is not its set's
            const line = named.get(`${t.name}/${f}`); if (line === undefined) continue;
            some = true; add(`${when}: ${f} named`);
            const says = f === "item" && e.mega ? e.megaStone : when === "before" && f === "ability" && mon.ability_received ? null : when === "before" && f === "item" && mon.item_received ? null : e[f];
            if (says === t[f]) continue;
            if (says !== null) { add(`${when}: ${f} WRONG`, `${mon.name}: ${says} for ${t[f]}`); continue; }
            gap = true; add(`${when}: ${f} left open`); if (cut.move) add(`${when}: ${f} left open, move request`);
            if (when === "now") add(`now: ${f} left open, first named by ${line.kind}`, `${mon.name} ${t[f]}: ${line.line}`);
          }
        });
        if (some) add(`${when}: requests with something named`); if (gap) add(`${when}: requests with a gap`); if (cut.move) { add(`${when}: move requests`); if (gap) add(`${when}: move requests with a gap`); }
      }
    }
  }
}
console.log("RESULT " + JSON.stringify({ format: GAME, seed: SEED, counts: st, games: Object.fromEntries(Object.entries(games).filter(([k]) => /open|WRONG|gap/.test(k)).map(([k, v]) => [k, v.size])) }));
for (const [k, v] of Object.entries(ex)) for (const x of v) console.log(`EX ${k} @ ${x}`.slice(0, 400));
process.exit(st["now: item WRONG"] || st["now: ability WRONG"] || !((st["PLANTED: ability left open"] ?? 0) > 0 && (st["PLANTED: item left open"] ?? 0) > 0) ? 1 : 0);
