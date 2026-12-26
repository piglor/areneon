/* eslint-disable */
// The reference of the native closed-regime block at each request of a channel (the loop crate, `SeatRows::belief_sheet`): the
// TypeScript belief and `opponentSheet` over the shared reader's state at every request of the first closed-regime battles, both
// seats. Every request has the SHA-256 of the block's JCS. A move request's block reads the own request's trapping flags through the
// engine (`createTrappingCheck`): its `trap` records what the check observed and every answer it gave (`shows`, per candidate), or
// null where the check declines. The Rust test replays the same channels through the loop's own reader, with a probe that answers
// from the recorded table, and holds every block and every observation equal.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-block-ref.ts [--check]
//   writes fixtures/native-loop/belief-blocks.json, or with --check fails when the committed file is not what this run gives.
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { interpretChannel, shownSpecies } from "../../public-state/src/index.ts";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";
import type { BeliefConfig } from "@areneon/schema/types/v1/belief-config.ts";
import { digest } from "../../opponent-model/src/canonical.ts";
import { belief } from "../../opponent-model/src/belief.ts";
import { SHEET_K, opponentSheet, refusedSheet, sheetRefusalOf } from "../../opponent-model/src/sheet.ts";
import { loadEngine } from "../../showdown-bridge/src/engine.ts";
import { loadMechanicsConfig } from "../../showdown-bridge/src/mechanics-config.ts";
import { checkScenario } from "../../showdown-bridge/src/mechanics-scenario.ts";
import { closedSheetFiles } from "../../showdown-bridge/src/closed-sheet-prior.ts";
import { type RandomBattleFile } from "../../showdown-bridge/src/random-corpus.ts";
import type { PokemonSet } from "../../showdown-bridge/src/engine.ts";
import type { TeamVocabulary as BridgeVocabulary } from "../../showdown-bridge/src/team-vocabulary.ts";
import { createTrappingCheck, type TrapLevel, type TrappingCheckContext } from "../../showdown-bridge/src/trapping-check.ts";

import { armPoolDetail } from "../../team-dataset/src/native-engine-arm-cli.ts";
import { FRESH_MIXES, freshSpec, traceOf } from "../../team-dataset/src/differential-battle.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = process.env.REF_OUT as string;
const [SHARD, OF, COUNT, SECONDS] = process.argv.slice(2, 6).map(Number) as [number, number, number, number];
const SEED = process.env.SEED ?? "trap-search-1";
const T0 = Date.now();

const active = JSON.parse(readFileSync(join(root, "config/regulation/active.json"), "utf8")) as { format_id: string };
const FORMAT = active.format_id;
const vocabularyFile = JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.json"), "utf8")) as TeamVocabulary;
const vocabularyHash = (JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.summary.json"), "utf8")) as { vocabulary_hash: string }).vocabulary_hash;
const vocabulary = { ...vocabularyFile, vocabulary_hash: vocabularyHash, shown_species: shownSpecies(FORMAT) };
const PRIOR_NAME = basename(closedSheetFiles(root, FORMAT).generator_prior_file);
const prior = JSON.parse(readFileSync(join(root, "config/opponent-model", FORMAT, PRIOR_NAME), "utf8")) as UsagePrior;
const CONFIG_NAME = "belief.v2.json";
const config = JSON.parse(readFileSync(join(root, "config/opponent-model", FORMAT, CONFIG_NAME), "utf8")) as BeliefConfig;
const BLOCK_HASH = "d".repeat(64);

/** What the trapping check observed at a request and every answer it gave, per candidate (`species|ability|item`). */
interface TrapRecord {
  observed: readonly TrapLevel[];
  shows: Record<string, readonly TrapLevel[]>;
}

type Outcome = { line: number; sha256: string; refusal: string | null; trap: TrapRecord | null };

/**
 * What the check answers for EVERY candidate of the roster at one request (one per count of informative own actives): the
 * belief only asks about the shown foes' species, so this is what holds an engine's check to the reference on the whole table,
 * trapping abilities included.
 */
interface Sweep {
  battle: string;
  player: string;
  line: number;
  observed: readonly TrapLevel[];
  shows: Record<string, readonly TrapLevel[]>;
}

const sweeps: Sweep[] = [];

const engine = loadEngine();
const context: TrappingCheckContext = { engine, vocabulary: vocabulary as unknown as BridgeVocabulary, scenario_id: checkScenario(engine, loadMechanicsConfig(FORMAT)) };

/** Every candidate whose species lists an ability that traps, asked at every request, with each of its abilities. */
const stats = { battles: 0, requests: 0, answers: 0, maybe: 0, trapped: 0, varied: 0, focused: 0 };
const own = new Set<string>();
const traps = new Set(engine.sim.Dex.mod(engine.sim.Dex.formats.get(FORMAT).mod).abilities.all().filter((a) => ["onFoeTrapPokemon", "onFoeMaybeTrapPokemon", "onAnyTrapPokemon", "onTrapPokemon"].some((h) => h in a)).map((a) => a.id as string));
const trappers = vocabulary.roster.filter((r) => r.abilities.some((a) => traps.has(a))).flatMap((r) => r.abilities.map((ability) => ({ species: r.id, ability, item: r.required_item ?? null })));

/** The answers of `check` for every ability of every roster entry, keyed as the belief's records are. */
function sweep(check: NonNullable<ReturnType<typeof createTrappingCheck>>): Record<string, readonly TrapLevel[]> {
  const shows: Record<string, readonly TrapLevel[]> = {};
  for (const entry of vocabulary.roster) {
    const item = entry.required_item ?? null;
    for (const ability of entry.abilities) shows[`${entry.id}|${ability}|${item ?? ""}`] = check.shows({ species: entry.id, ability, item });
  }
  return shows;
}

const copied = { requests: 0, blocks: 0, games: new Set<string>() };
/** The foes without the moves they used while they were transformed (the shared reader counts them as their own once the transformation is over). */
function own_moves(read: any, lines: readonly string[], player: string): { opponent: any; read: any } {
  const side = player === "p1" ? "p2" : "p1", on = new Set<string>(), before = new Map<string, Set<string>>(), took = new Map<string, Set<string>>();
  const id = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
  for (const text of lines) {
    const [, kind = "", who = "", what = ""] = text.split("|"); if (!who.startsWith(side)) continue; const name = who.slice(who.indexOf(": ") + 2);
    if (kind === "-transform") on.add(name); if (kind === "switch" || kind === "drag" || kind === "faint") on.delete(name);
    if (kind !== "move" || text.includes("|[from]")) continue; const to = on.has(name) ? took : before; if (!to.has(name)) to.set(name, new Set()); to.get(name)!.add(id(what));
  }
  const wrong = (mon: any, move: string) => took.get(mon.name)?.has(move) === true && !before.get(mon.name)?.has(move) && !mon.volatiles.includes("transform");
  if (!read.roster.some((mon: any) => mon.moves_revealed.some((move: string) => wrong(mon, move)))) return { opponent: read, read };
  copied.requests++;
  return { opponent: { ...read, roster: read.roster.map((mon: any) => ({ ...mon, moves_revealed: mon.moves_revealed.filter((move: string) => !wrong(mon, move)) })) }, read };
}

function reference(file: RandomBattleFile, player: "p1" | "p2"): { player: string; outcomes: Outcome[] } {
  const lines = file.channels[player].lines;
  const outcomes: Outcome[] = [];
  lines.forEach((text, line) => {
    if (!text.startsWith("|request|") || text.startsWith("|request|null")) return;
    const run = interpretChannel(player, lines.slice(0, line + 1));
    const frame = run.frames[run.frames.length - 1];
    if (frame === undefined || frame.kind !== "request") throw new Error("the channel does not end in a request");
    const { opponent, read } = own_moves(frame.state.opponent, lines.slice(0, line + 1), player);
    const request = JSON.parse(text.slice("|request|".length));
    const check = createTrappingCheck(context, { request, team: file.teams[player] as PokemonSet[], state: frame.state });
    const trap: TrapRecord | null = check === null ? null : { observed: check.observed, shows: {} };
    const trapping = check === null || trap === null ? null : {
      observed: check.observed,
      shows(candidate: { species: string; ability: string; item: string | null }): readonly TrapLevel[] {
        const answer = check.shows(candidate);
        trap.shows[`${candidate.species}|${candidate.ability}|${candidate.item ?? ""}`] = answer;
        return answer;
      },
    };
    if (check !== null && trap !== null) {
      for (const c of trappers) trap.shows[`${c.species}|${c.ability}|${c.item ?? ""}`] = check.shows(c);
      stats.requests++;
      for (const [k, v] of Object.entries(trap.shows)) { stats.answers++; if (v.some((x) => x === 2)) stats.trapped++; else if (v.some((x) => x === 1)) stats.maybe++; void k; }
      for (const mon of request.side.pokemon.slice(0, 2)) own.add(`${mon.details.split(",")[0]}|${mon.ability}|${mon.item}`);
    }
    if (check !== null && process.env.SWEEP === "1" && stats.requests % 9 === 4 && sweeps.filter((done) => done.battle === file.id).length < 2) {
      sweeps.push({ battle: file.id, player, line, observed: check.observed, shows: sweep(check) });
    }
    try {
      const block = opponentSheet(belief({ prior, vocabulary, config, opponent, flags: run.flags, trapping }), opponent, BLOCK_HASH, SHEET_K);
      outcomes.push({ line, sha256: digest(block), refusal: null, trap });
      if (read !== opponent) {
        let before: string; try { before = digest(opponentSheet(belief({ prior, vocabulary, config, opponent: read, flags: run.flags, trapping }), read, BLOCK_HASH, SHEET_K)); } catch { before = "refused"; }
        if (before !== digest(block)) { copied.blocks++; copied.games.add(file.id); }
      }
    } catch (error) {
      const code = sheetRefusalOf(error);
      if (code === null) throw error;
      outcomes.push({ line, sha256: digest(refusedSheet(opponent, code, BLOCK_HASH)), refusal: code, trap });
    }
  });
  return { player, outcomes };
}

const pool = armPoolDetail(engine, process.env.DATASET as string).pool;
const battles: unknown[] = [];
const holds = (team: readonly unknown[], test: (set: PokemonSet) => boolean) => (team as PokemonSet[]).some(test);
const idOf = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
/** Teams with Gengar's Mega Stone; among them those that hand abilities about; teams with any Mega Stone. */
const TAGGERS = pool.teams.filter((t) => holds(t, (x) => idOf(x.item) === "gengarite"));
const TAGGERS_THAT_CHANGE = TAGGERS.filter((t) => holds(t, (x) => ["mummy", "wanderingspirit", "lingeringaroma"].includes(idOf(x.ability)) || x.moves.some((m) => ["skillswap", "worryseed", "simplebeam", "entrainment", "doodle", "gastroacid"].includes(idOf(m)))));
const MEGAS = pool.teams.filter((t) => holds(t, (x) => idOf(x.item) !== "gengarite" && /ite( [xyz])?$/i.test(x.item) && idOf(x.item) !== "eviolite"));
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(FORMAT).mod);
const validator = engine.sim.TeamValidator.get(FORMAT);
const ITEMS = dex.items.all().filter((x) => !(x as { isNonstandard?: string | null }).isNonstandard && !(x as { megaStone?: unknown }).megaStone).map((x) => x.name);
/** Every second battle: other items and abilities on the pool's sets, kept where the validator takes the team, so that the own side holds what no generated team does. */
function vary(teams: Record<"p1" | "p2", PokemonSet[]>, i: number): void {
  let s = (i * 2654435761) >>> 0;
  const draw = (n: number) => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return Math.floor((s / 4294967296) * n); };
  for (const seat of ["p1", "p2"] as const) teams[seat].forEach((set, k) => {
    for (const change of [{ item: ITEMS[draw(ITEMS.length)] as string }, { ability: Object.values(dex.species.get(set.species).abilities)[draw(Object.values(dex.species.get(set.species).abilities).length)] as string }]) {
      if ("item" in change && (dex.items.get(set.item) as { megaStone?: unknown }).megaStone && draw(2) === 0) continue;
      const next = teams[seat].map((x, at) => (at === k ? { ...structuredClone(x), ...change } : x)) as PokemonSet[];
      if (validator.validateTeam(structuredClone(next) as PokemonSet[]) === null) { teams[seat][k] = next[k] as PokemonSet; stats.varied++; }
    }
  });
}
for (let i = SHARD; i < COUNT && (Date.now() - T0) / 1000 < SECONDS; i += OF) {
  const spec = freshSpec(SEED, pool, i, FORMAT, 100, FRESH_MIXES);
  if (Math.floor(i / OF) % 2 === 0) {
    const at = (list: typeof pool.teams, salt: number) => list[((Math.imul(i + salt, 2654435761) >>> 0) % list.length)] as never;
    const foe = i % 2 === 0 ? "p1" : "p2";
    (spec.teams as unknown as Record<string, unknown>)[foe] = at(Math.floor(i / OF) % 4 === 0 && TAGGERS_THAT_CHANGE.length > 0 ? TAGGERS_THAT_CHANGE : TAGGERS, 1);
    (spec.teams as unknown as Record<string, unknown>)[foe === "p1" ? "p2" : "p1"] = at(MEGAS, 2);
    stats.focused++;
  }
  if (Math.floor(i / OF) % 3 === 1) vary(spec.teams as unknown as Record<"p1" | "p2", PokemonSet[]>, i);
  const trace = await traceOf(engine, spec);
  const lines = (seat: "p1" | "p2") => trace.steps.flatMap((s) => s.channels[seat]);
  const file = { id: `spike-${String(i)}`, seed: trace.seed, teams: trace.teams, channels: { p1: { lines: lines("p1") }, p2: { lines: lines("p2") } } } as unknown as RandomBattleFile;
  writeFileSync(join(root, "fixtures/showdown", FORMAT, "random", `${file.id}.json`), JSON.stringify(file));
  battles.push({ id: file.id, seats: (["p1", "p2"] as const).map((player) => reference(file, player)) });
  stats.battles++;
}
writeFileSync(OUT, JSON.stringify({ prior: PRIOR_NAME, config: CONFIG_NAME, block_hash: BLOCK_HASH, battles, sweeps }));
console.log("END reference", JSON.stringify({ ...stats, config: CONFIG_NAME, copied: { requests: copied.requests, blocks: copied.blocks, games: [...copied.games] }, taggers: [TAGGERS.length, TAGGERS_THAT_CHANGE.length, MEGAS.length], traps: [...traps], own_states: own.size, sweeps: sweeps.length, seconds: Math.round((Date.now() - T0) / 1000) }));
process.exit(0);
