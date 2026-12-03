// The legality-cache measurement and prewarm tool of the native observation path (ADR-033 section 5, step A4):
//   node packages/showdown-bridge/scripts/legality-tool.ts measure          # keys and miss shares over the committed channel corpora
//   node packages/showdown-bridge/scripts/legality-tool.ts prewarm-sets OUT # the prewarm key list: every roster entry with no revealed facts, for every ability
// `measure` puts each opposing active of each request through `preValidationSet` (as `buildAssumedSet` does) and counts the
// cache keys exactly as the section 5 table does: lookups, distinct keys, the share of lookups that were first sightings and
// the decisions with at least one miss, over the corpora in file order with one cache that is never cleared. It prints
// counts only. `prewarm-sets` writes the sets (JSON, with the format and pin) that `areneon-observe`'s `legality-cache prewarm` asks the
// service about. A test tool: it decides nothing and is never a runtime path.
import { readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { interpretChannel, type PublicMon, type PublicState } from "@areneon/public-state";
import { loadDamageAwareConfig } from "../src/damage-aware-config.ts";
import { AssumedSetError, preValidationSet } from "../src/damage-aware-assumed-set.ts";
import { loadEngine, type Engine, type PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { legalityKey } from "../src/legality-service.ts";
import type { TeamVocabulary } from "../src/team-vocabulary.ts";
import { readBattle } from "./native-observation-ref.ts";

const ROOT = join(import.meta.dirname, "..", "..", "..");
const FORMAT_DIR = join(ROOT, "fixtures", "showdown", GOLDEN_FORMAT);
/** The channel corpora, as the gates read them: directory and whether the files are `b<N>.json` or `battle.json`. */
export const CORPORA: readonly [string, boolean][] = [["random", true], ["unavailable", true], ["illusion", false], ["transform", false], ["baton-pass", false], ["fling", false], ["revival", false], ["search-fidelity", true]];

export interface Lookup {
  /** The channel file and seat. */
  channel: string;
  /** The line index of the request. */
  request: number;
  key: string;
  set: PokemonSet;
  /** A public status with no revealed ability: the declared-status round may follow (the second legality round). */
  status_round: boolean;
}

export interface ToolContext {
  engine: Engine;
  vocabulary: TeamVocabulary;
  config: ReturnType<typeof loadDamageAwareConfig>;
}

export function toolContext(): ToolContext {
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const vocabulary = goldenTeamVocabulary();
  return { engine, vocabulary, config: loadDamageAwareConfig("v1", vocabulary) };
}

/** Every cache lookup the first round of `assumedForG` makes at each request of each seat of each channel, in order. */
export function* corpusLookups(context: ToolContext, only?: readonly string[]): Generator<Lookup> {
  for (const [dir, numbered] of CORPORA) {
    const names = readdirSync(join(FORMAT_DIR, dir)).filter((n) => (numbered ? /^b\d+\.json$/.test(n) : n === "battle.json")).sort();
    for (const name of names) {
      const file = `fixtures/showdown/${GOLDEN_FORMAT}/${dir}/${name}`;
      if (only !== undefined && !only.includes(file)) continue;
      for (const seat of ["p1", "p2"]) {
        const { lines } = readBattle({ view: "assumed-sets", root: ROOT, corpus: dir, file, seat });
        const run = interpretChannel(seat, lines);
        for (const [index, line] of lines.entries()) {
          if (!line.startsWith("|request|")) continue;
          const state = (run.frames[index + 1] as { state: PublicState }).state;
          for (const mon of state.opponent.roster.filter((m) => m.active_slot !== null)) {
            let set: PokemonSet;
            try {
              set = preValidationSet({ engine: context.engine, vocabulary: context.vocabulary, config: context.config }, mon).set;
            } catch (error) {
              if (error instanceof AssumedSetError) continue;
              throw error;
            }
            yield { channel: `${file}|${seat}`, request: index, key: legalityKey(GOLDEN_FORMAT, context.engine.commit, set), set, status_round: mon.status !== null && mon.ability === null };
          }
        }
      }
    }
  }
}

export interface MissCounts {
  lookups: number;
  distinct: number;
  misses: number;
  decisions: number;
  decisions_with_miss: number;
  status_rounds: number;
}

/** The section 5 counts over a lookup stream: a miss is a first sighting, the cache is never cleared, a decision is one (channel, request). */
export function missCounts(lookups: Iterable<Lookup>): MissCounts {
  const seen = new Set<string>();
  const counts: MissCounts = { lookups: 0, distinct: 0, misses: 0, decisions: 0, decisions_with_miss: 0, status_rounds: 0 };
  let current = "";
  let missed = false;
  for (const lookup of lookups) {
    const decision = `${lookup.channel}#${lookup.request}`;
    if (decision !== current) {
      if (missed) counts.decisions_with_miss += 1;
      current = decision;
      missed = false;
      counts.decisions += 1;
    }
    counts.lookups += 1;
    if (lookup.status_round) counts.status_rounds += 1;
    if (!seen.has(lookup.key)) {
      seen.add(lookup.key);
      counts.misses += 1;
      missed = true;
    }
  }
  if (missed) counts.decisions_with_miss += 1;
  counts.distinct = seen.size;
  return counts;
}

/**
 * The prewarm sets: for every roster entry, one set per ability it lists, as `buildAssumedSet` builds the first request of a Pokemon
 * with no revealed facts (the first ability is the record's pick; each later one is the pick once the earlier are ruled out).
 */
export function prewarmSets(context: ToolContext): PokemonSet[] {
  const out: PokemonSet[] = [];
  for (const entry of context.vocabulary.roster) {
    const ruledOut: string[] = [];
    for (let i = 0; i < entry.abilities.length; i += 1) {
      const set = preValidationSet(context, unrevealed(entry.id), ruledOut).set;
      out.push(set);
      ruledOut.push(set.ability);
    }
  }
  return out;
}

const unrevealed = (species: string): PublicMon => ({
  own: false, name: null, base_species: species, species, temp_species: null, level: null, gender: null, shiny: false, hp_num: null, hp_den: null, status: null, fainted: false,
  brought: null, active_slot: null, boosts: {}, volatiles: [], moves_revealed: [], item: null, item_known: false, item_lost: false, item_received: false, ability: null,
  ability_received: false, ability_suppressed: false, mega: false, mega_stone: null, stats: null, moves_own: null, pp: {}, can_mega_evo: false,
});

if (import.meta.url === `file://${process.argv[1]}`) {
  const [command, out] = process.argv.slice(2);
  const context = toolContext();
  if (command === "measure" && out === undefined) {
    console.log(JSON.stringify(missCounts(corpusLookups(context))));
  } else if (command === "prewarm-sets" && out !== undefined) {
    const sets = prewarmSets(context);
    writeFileSync(out, `${JSON.stringify({ data_class: "synthetic", format_id: GOLDEN_FORMAT, showdown_commit: context.engine.commit, sets })}\n`);
    console.log(`wrote ${sets.length} sets`);
  } else {
    console.error("usage: legality-tool.ts measure | prewarm-sets OUT");
    process.exit(2);
  }
}
