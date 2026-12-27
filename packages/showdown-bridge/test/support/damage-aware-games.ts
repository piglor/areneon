// Record whole games of the TS `damage-aware@v3` actor for the native port's equality test (ADR-032 L4b-2b, #1588): the committed
// corpora's front battles and invariance pairs. The recorder itself is `src/damage-aware-games.ts` (the admission script's fresh
// corpus uses it too); this file is the committed record's recipe, so `fixtures/loop/<format>/damage-aware-v3/games.json` stays what it was.
import { join } from "node:path";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../../src/golden.ts";
import { loadDamageAwareConfig } from "../../src/damage-aware-config.ts";
import { loadMechanicsConfig } from "../../src/mechanics-config.ts";
import { loadRandomCorpus, RANDOM_DIR, UNAVAILABLE_DIR } from "../../src/random-corpus.ts";
import type { Player } from "../../src/runner.ts";
import { type GamesRecord, newRecordedInto, playRecorded, type RecordedGame, type RecorderContext, recordedTables } from "../../src/damage-aware-games.ts";
import { importPaste } from "../../src/teams.ts";
import { engine, snapshot, vocabulary } from "../damage-aware-support.ts";
import { mutated, withGenders } from "../damage-aware-invariance-support.ts";

export type { GameDecision, GamesRecord, RecordedGame, Reply } from "../../src/damage-aware-games.ts";

export interface GamesOptions {
  perCorpus: number;
  pairs: number;
  maxTurns: number;
}

/** Record the games: the corpora's front battles (the seat alternates, three kinds of opponent) and invariance pairs. */
export async function recordGames(options: GamesOptions): Promise<GamesRecord> {
  const config = loadDamageAwareConfig("v3", vocabulary);
  const mechanics = loadMechanicsConfig(GOLDEN_FORMAT);
  const ctx: RecorderContext = { engine, vocabulary, snapshot, config, mechanics };
  const into = newRecordedInto();
  const corpora = [
    { name: "random", battles: loadRandomCorpus(RANDOM_DIR) },
    { name: "unavailable", battles: loadRandomCorpus(UNAVAILABLE_DIR) },
    { name: "search-fidelity", battles: loadRandomCorpus(join(GOLDEN_DIR, "search-fidelity")) },
  ];
  const opponents = ["random-legal", "pending-first"] as const;
  const games: RecordedGame[] = [];
  let ordinal = 0;
  for (const corpus of corpora) {
    for (const battle of corpus.battles.slice(0, options.perCorpus)) {
      const seat: Player = ordinal % 2 === 0 ? "p1" : "p2";
      games.push(await playRecorded(ctx, into, { corpus: corpus.name, battle: battle.id, pair: null, seat, opponent: opponents[ordinal % opponents.length] as string, seed: battle.seed, teams: battle.teams, actor_seeds: battle.actor_seeds }, options.maxTurns));
      ordinal += 1;
    }
  }
  // invariance pairs: the actor on p1 against a first-legal opponent whose team differs in nature, Stat Points, items and moves 2 to 4
  for (const battle of loadRandomCorpus(RANDOM_DIR).slice(0, options.pairs)) {
    const base = { p1: withGenders(battle.teams.p1), p2: withGenders(battle.teams.p2) };
    const twin = { p1: base.p1, p2: withGenders(mutated(base.p2)) };
    for (const [index, teams] of [base, twin].entries()) {
      games.push(await playRecorded(ctx, into, { corpus: "invariance", battle: battle.id, pair: battle.id, seat: "p1", opponent: "first-legal", seed: battle.seed, teams, actor_seeds: battle.actor_seeds }, options.maxTurns));
      void index;
    }
  }
  const { legality, probe } = recordedTables(ctx, into);
  return { schema_version: 1, kind: "damage-aware-games", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: options.maxTurns, games, legality, probe };
}

const set = (species: string, ability: string, moves: readonly string[]): string => `${species}\nAbility: ${ability}\nLevel: 50\nEVs: 32 HP / 32 SpA\nModest Nature\n${moves.map((move) => `- ${move}\n`).join("")}\n`;
const BENCH = [set("Milotic", "Marvel Scale", ["Protect", "Scald"]), set("Snorlax", "Thick Fat", ["Protect", "Body Slam"]), set("Corviknight", "Pressure", ["Protect", "Iron Head"]), set("Sylveon", "Pixilate", ["Protect", "Hyper Voice"])];

/** One game with a cosmetic form on both sides, the actor's own one without a nickname: the engine data has no row for such a form. */
export async function recordCosmeticForms(): Promise<GamesRecord> {
  const ctx: RecorderContext = { engine, vocabulary, snapshot, config: loadDamageAwareConfig("v3", vocabulary), mechanics: loadMechanicsConfig(GOLDEN_FORMAT) };
  const into = newRecordedInto();
  const teams = {
    p1: importPaste(engine, [set("Florges-Blue", "Flower Veil", ["Moonblast", "Psychic", "Protect"]), set("Espeon", "Magic Bounce", ["Psychic", "Shadow Ball", "Protect"]), ...BENCH].join("")),
    p2: importPaste(engine, [set("Furfrou-Star", "Fur Coat", ["Protect", "Thunder Wave"]), set("Umbreon", "Inner Focus", ["Protect", "Calm Mind"]), ...BENCH].join("")),
  };
  const game = await playRecorded(ctx, into, { corpus: "forms", battle: "cosmetic-forms", pair: null, seat: "p1", opponent: "first-legal", seed: "sodium,00000000000000000000000000000001", teams, actor_seeds: { p1: 1, p2: 2 } }, 12);
  const { legality, probe } = recordedTables(ctx, into);
  return { schema_version: 1, kind: "damage-aware-games", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: 12, games: [game], legality, probe };
}

/** One game in which a terrain replaces another as the leads enter: the actor's reader keeps the first one, also when none is in play any more. */
export async function recordReplacedTerrain(): Promise<GamesRecord> {
  const ctx: RecorderContext = { engine, vocabulary, snapshot, config: loadDamageAwareConfig("v3", vocabulary), mechanics: loadMechanicsConfig(GOLDEN_FORMAT) };
  const into = newRecordedInto();
  const teams = {
    p1: importPaste(engine, [set("Pincurchin", "Electric Surge", ["Rising Voltage", "Scald", "Protect"]), set("Espeon", "Magic Bounce", ["Psychic", "Shadow Ball", "Protect"]), ...BENCH].join("")),
    p2: importPaste(engine, [set("Rillaboom", "Grassy Surge", ["Protect", "Swords Dance"]), set("Umbreon", "Inner Focus", ["Protect", "Calm Mind"]), ...BENCH].join("")),
  };
  const game = await playRecorded(ctx, into, { corpus: "terrain", battle: "a-replaced-terrain", pair: null, seat: "p1", opponent: "first-legal", seed: "sodium,00000000000000000000000000000001", teams, actor_seeds: { p1: 1, p2: 2 } }, 12);
  const { legality, probe } = recordedTables(ctx, into);
  return { schema_version: 1, kind: "damage-aware-games", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: 12, games: [game], legality, probe };
}
