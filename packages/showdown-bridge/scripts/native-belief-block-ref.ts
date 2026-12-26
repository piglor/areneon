// The reference of the native closed-regime block at each request of a channel (the loop crate, `SeatRows::belief_sheet`): the
// TypeScript belief and `opponentSheet` over the shared reader's state at every request of the first closed-regime battles, both
// seats. Every request has the SHA-256 of the block's JCS. A move request's block reads the own request's trapping flags through the
// engine (`createTrappingCheck`): its `trap` records what the check observed and every answer it gave (`shows`, per candidate), or
// null where the check declines. The Rust test replays the same channels through the loop's own reader, with a probe that answers
// from the recorded table, and holds every block and every observation equal.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-block-ref.ts [--check]
//   writes fixtures/native-loop/belief-blocks.json and belief-blocks-states.json (the games in which items, abilities and moves are not the
//   set's own), or with --check fails when a committed file is not what this run gives.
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
const OUT = "fixtures/native-loop/belief-blocks.json";
const OUT_STATES = "fixtures/native-loop/belief-blocks-states.json";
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

for (const [out, made] of [[OUT, build()], [OUT_STATES, buildStates()]] as const) {
  const text = `${JSON.stringify(made, null, 1)}\n`;
  if (!process.argv.includes("--check")) writeFileSync(join(root, out), text);
  else if (readFileSync(join(root, out), "utf8") !== text) {
    process.stderr.write(`${out} is not what the belief gives: regenerate it\n`);
    process.exit(1);
  }
}
