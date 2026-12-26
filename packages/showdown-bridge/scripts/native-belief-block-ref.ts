// The reference of the native closed-regime block at each request of a channel (the loop crate, `SeatRows::belief_sheet`): the
// TypeScript belief and `opponentSheet` over the shared reader's state at every request of the first closed-regime battles, both
// seats. Every request has the SHA-256 of the block's JCS. A move request's block reads the own request's trapping flags through the
// engine (`createTrappingCheck`): its `trap` records what the check observed and every answer it gave (`shows`, per candidate), or
// null where the check declines. The Rust test replays the same channels through the loop's own reader, with a probe that answers
// from the recorded table, and holds every block and every observation equal.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-block-ref.ts [--check]
//   writes belief-blocks.json, belief-blocks-states.json and trap-scenes.json in fixtures/native-loop, or with --check fails when a
//   committed file is not what this run gives.
//
// `belief-blocks-states.json` holds the games in which items, abilities and moves are not the set's own.
// `trap-scenes.json` holds short battles played here for states the corpus does not reach, with their channels: states in which
// the trapping check declines, or answers, for a reason that only its own reading of the channel gives.
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { interpretChannel, setFactsSide, shownSpecies } from "@areneon/public-state";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";
import type { BeliefConfig } from "@areneon/schema/types/v1/belief-config.ts";
import { digest } from "../../opponent-model/src/canonical.ts";
import { belief } from "../../opponent-model/src/belief.ts";
import { SHEET_K, opponentSheet, refusedSheet, sheetRefusalOf } from "../../opponent-model/src/sheet.ts";
import { loadEngine } from "../src/engine.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { checkScenario } from "../src/mechanics-scenario.ts";
import { closedSheetFiles } from "../src/closed-sheet-prior.ts";
import { loadRandomCorpus, type RandomBattleFile } from "../src/random-corpus.ts";
import type { PokemonSet } from "../src/engine.ts";
import type { TeamVocabulary as BridgeVocabulary } from "../src/team-vocabulary.ts";
import { createTrappingCheck, type TrapLevel, type TrappingCheckContext } from "../src/trapping-check.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/belief-blocks.json");
const STATES_OUT = join(root, "fixtures/native-loop/belief-blocks-states.json");
const SCENES_OUT = join(root, "fixtures/native-loop/trap-scenes.json");
const BATTLES = 4;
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

/** Games with a copied, a called or a disguised Pokemon's moves, a thrown item and abilities that change hands, by path. */
const special = (name: string): string => `fixtures/showdown/${FORMAT}/${name}.json`;
const STATES = ["fixtures/held-facts/copied-moves-battle.json", special("transform/battle"), special("illusion/battle"), special("fling/battle"), special("random/b22"), special("random/b26"), special("random/b28"), special("random/b36"), special("random/b39")];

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

let sweeps: Sweep[] = [];

const engine = loadEngine();
const context: TrappingCheckContext = { engine, vocabulary: vocabulary as unknown as BridgeVocabulary, scenario_id: checkScenario(engine, loadMechanicsConfig(FORMAT)) };

/** The answers of `check` for every ability of every roster entry, keyed as the belief's records are. */
function sweep(check: NonNullable<ReturnType<typeof createTrappingCheck>>): Record<string, readonly TrapLevel[]> {
  const shows: Record<string, readonly TrapLevel[]> = {};
  for (const entry of vocabulary.roster) {
    const item = entry.required_item ?? null;
    for (const ability of entry.abilities) shows[`${entry.id}|${ability}|${item ?? ""}`] = check.shows({ species: entry.id, ability, item });
  }
  return shows;
}

function reference(file: RandomBattleFile, player: "p1" | "p2"): { player: string; outcomes: Outcome[] } {
  const lines = file.channels[player].lines;
  const outcomes: Outcome[] = [];
  lines.forEach((text, line) => {
    if (!text.startsWith("|request|") || text.startsWith("|request|null")) return;
    const run = interpretChannel(player, lines.slice(0, line + 1));
    const frame = run.frames[run.frames.length - 1];
    if (frame === undefined || frame.kind !== "request") throw new Error("the channel does not end in a request");
    const opponent = setFactsSide(player, lines.slice(0, line + 1), frame.state.opponent);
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
    if (check !== null && !sweeps.some((done) => done.observed.length === check.observed.length)) {
      sweeps.push({ battle: file.id, player, line, observed: check.observed, shows: sweep(check) });
    }
    try {
      const block = opponentSheet(belief({ prior, vocabulary, config, opponent, flags: run.flags, trapping }), opponent, BLOCK_HASH, SHEET_K);
      outcomes.push({ line, sha256: digest(block), refusal: null, trap });
    } catch (error) {
      const code = sheetRefusalOf(error);
      if (code === null) throw error;
      outcomes.push({ line, sha256: digest(refusedSheet(opponent, code, BLOCK_HASH)), refusal: code, trap });
    }
  });
  return { player, outcomes };
}

const PLAYERS = ["p1", "p2"] as const;
const head = { prior: PRIOR_NAME, config: CONFIG_NAME, block_hash: BLOCK_HASH };

export function build(): unknown {
  sweeps = [];
  const battles = loadRandomCorpus()
    .slice(0, BATTLES)
    .map((file) => ({ id: file.id, seats: PLAYERS.map((player) => reference(file, player)) }));
  return { ...head, battles, sweeps };
}

export function buildStates(): unknown {
  const battles = STATES.map((path) => {
    const file = JSON.parse(readFileSync(join(root, path), "utf8")) as RandomBattleFile;
    return { id: file.id, path, seats: PLAYERS.filter((player) => file.channels[player] !== undefined).map((player) => reference(file, player)) };
  });
  return { ...head, battles };
}

/** A short battle: the own (p1) and the opposing (p2) team, and what each side chooses, turn by turn. */
interface Scene {
  id: string;
  own: readonly PokemonSet[];
  foe: readonly PokemonSet[];
  turns: readonly (readonly [string, string])[];
}

const stats = (value: number) => ({ hp: value, atk: value, def: value, spa: value, spd: value, spe: value });
const pokemon = (species: string, ability: string, moves: string[], item = "", name = species): PokemonSet =>
  ({ name, species, item, ability, moves, nature: "Serious", gender: "", evs: stats(0), ivs: stats(31), level: 50 });
const bench = [pokemon("Milotic", "Marvel Scale", ["Protect"]), pokemon("Florges", "Flower Veil", ["Protect"]), pokemon("Snorlax", "Thick Fat", ["Protect"]), pokemon("Corviknight", "Pressure", ["Protect"])];
const calm = (species: string, ability: string, item = "") => pokemon(species, ability, ["Calm Mind", "Protect"], item);
const IDLE = ["move 1, move 1", "move 1, move 1"] as const;
const EVOLVES = ["move 1, move 1", "move 1 mega, move 1"] as const;
const tagger = calm("Gengar", "Cursed Body", "Gengarite");

const SCENES: readonly Scene[] = [
  // A terrain another one replaced, which then ends: the shared reader still holds the first, so the check declines.
  { id: "a-replaced-terrain", own: [calm("Pincurchin", "Electric Surge"), pokemon("Clefable", "Magic Guard", ["Grassy Terrain", "Calm Mind"]), ...bench], foe: [tagger, calm("Espeon", "Synchronize"), ...bench], turns: [EVOLVES, ["move 1, move 2", "move 1, move 1"], ["move 1, move 2", "move 1, move 1"], ["move 1, move 2", "move 1, move 1"], ["move 1, move 2", "move 1, move 1"], ["move 1, move 2", "move 1, move 1"]] },
  // One terrain that ends: nothing is held, the check answers again.
  { id: "a-terrain-that-ends", own: [calm("Espeon", "Synchronize"), pokemon("Clefable", "Magic Guard", ["Grassy Terrain", "Calm Mind"]), ...bench], foe: [tagger, calm("Slowbro", "Oblivious"), ...bench], turns: [EVOLVES, ["move 1, move 2", "move 1, move 1"], ["move 1, move 2", "move 1, move 1"], ["move 1, move 2", "move 1, move 1"], ["move 1, move 2", "move 1, move 1"]] },
  // A volatile that starts under a numbered name and ends under the bare one: the shared reader still holds it.
  { id: "a-used-stockpile", own: [calm("Clefable", "Magic Guard"), pokemon("Arbok", "Shed Skin", ["Stockpile", "Swallow", "Coil"]), ...bench], foe: [tagger, calm("Espeon", "Synchronize"), ...bench], turns: [["move 1, move 3", "move 1, move 1"], IDLE, ["move 1, move 2", "move 1, move 1"], ["move 1, move 3", "move 1 mega, move 1"]] },
  // The start changes an own forme (the candidate's ability brings the sun): the scenario is not the real state.
  { id: "an-own-forme-the-weather-changes", own: [calm("Castform", "Forecast"), calm("Clefable", "Magic Guard"), ...bench], foe: [tagger, calm("Torkoal", "White Smoke"), ...bench], turns: [EVOLVES] },
  // An ability that cannot be suppressed stays when the forme the request shows is set: the scenario is judged.
  { id: "an-ability-that-stays", own: [pokemon("Greninja-Bond", "Battle Bond", ["Protect", "Calm Mind"], "", "Greninja"), calm("Clefable", "Magic Guard"), ...bench], foe: [tagger, calm("Espeon", "Synchronize"), ...bench], turns: [["move 2, move 1", "move 1 mega, move 1"]] },
  // An own Mega that a contact move gave another ability than its forme's: the scenario gives the forme its own back.
  { id: "an-own-mega-with-another-ability", own: [pokemon("Gyarados", "Intimidate", ["Crunch"], "Gyaradosite"), calm("Clefable", "Magic Guard"), ...bench], foe: [tagger, calm("Cofagrigus", "Mummy"), ...bench], turns: [["move 1 2 mega, move 1", "move 1 mega, move 1"], ["move 1 2, move 1", "move 1, move 1"]] },
];

/** Play a scene on the pinned engine: each side's own channel, its requests in it. */
function play(scene: Scene): RandomBattleFile {
  const seed = "sodium,00000000000000000000000000000001";
  const battle = new engine.sim.Battle({ formatid: FORMAT as never, seed: seed as never });
  const log = (battle as unknown as { log: string[] }).log;
  const lines: Record<"p1" | "p2", string[]> = { p1: [], p2: [] };
  let read = 0;
  const take = (): void => {
    const news = log.slice(read);
    read = log.length;
    for (const [at, seat] of (["p1", "p2"] as const).entries()) {
      for (let i = 0; i < news.length; i++) {
        const split = /^\|split\|(p[12])$/.exec(news[i] as string);
        if (split === null) lines[seat].push(news[i] as string);
        else {
          lines[seat].push(news[i + (split[1] === seat ? 1 : 2)] as string);
          i += 2;
        }
      }
      lines[seat].push(`|request|${JSON.stringify(battle.sides[at]?.activeRequest)}`);
    }
  };
  const teams = { p1: scene.own.map((set) => structuredClone(set)), p2: scene.foe.map((set) => structuredClone(set)) };
  for (const seat of ["p1", "p2"] as const) battle.setPlayer(seat, { name: seat, team: structuredClone(teams[seat]) as never });
  take();
  for (const [own, foe] of [["team 1234", "team 1234"] as const, ...scene.turns]) {
    if (!battle.choose("p1", own) || !battle.choose("p2", foe)) throw new Error(`${scene.id}: the engine refused a choice (${String(battle.sides[0]?.choice.error)} ${String(battle.sides[1]?.choice.error)})`);
    take();
  }
  const kept = (seat: "p1" | "p2") => ({ lines: lines[seat].filter((line) => line !== "" && !line.startsWith("|t:|")) });
  return { id: scene.id, seed, teams, channels: { p1: kept("p1"), p2: kept("p2") } } as unknown as RandomBattleFile;
}

export function scenes(): unknown {
  const played = SCENES.map((scene) => play(scene));
  return {
    data_class: "synthetic",
    prior: PRIOR_NAME,
    config: CONFIG_NAME,
    block_hash: BLOCK_HASH,
    battles: played.map((file) => ({ id: file.id, teams: { p1: file.teams.p1 }, channels: { p1: file.channels.p1 }, seats: [reference(file, "p1")] })),
    sweeps: [],
  };
}

const texts = [
  [OUT, `${JSON.stringify(build(), null, 1)}\n`],
  [STATES_OUT, `${JSON.stringify(buildStates(), null, 1)}\n`],
  [SCENES_OUT, `${JSON.stringify(scenes(), null, 1)}\n`],
] as const;
if (process.argv.includes("--check")) {
  for (const [file, text] of texts) {
    if (readFileSync(file, "utf8") === text) continue;
    process.stderr.write(`fixtures/native-loop/${basename(file)} is not what the belief gives: regenerate it\n`);
    process.exit(1);
  }
} else {
  for (const [file, text] of texts) writeFileSync(file, text);
}
