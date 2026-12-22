// The reference of the native open-regime block at each request of a channel (the loop crate, `SeatRows::open_sheet`): the
// production builder (`createSheetBuilder` in the open regime, called through `sheetForChannel`) over the committed open-regime
// corpus, both seats, with a belief port over the committed prior as the composition root builds one. Every request has the
// SHA-256 of the block's JCS, or the words of the builder's refusal. A move request's block reads the own request's trapping flags
// through the engine: its `trap` records what the check observed and every answer it gave (`shows`, per candidate), or null where
// the check declines. The Rust test replays the same channels through the loop's own reader, with a probe that answers from the
// recorded table, and holds every block, every observation and the candidates asked equal.
//
// Usage: node packages/showdown-bridge/scripts/native-open-block-ref.ts [--check]
//   writes fixtures/native-loop/open-blocks.json, or with --check fails when the committed file is not what this run gives.
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { shownSpecies } from "@areneon/public-state";
import { closedSheetFiles } from "../src/closed-sheet-prior.ts";
import { fileURLToPath } from "node:url";
import type { BeliefConfig } from "@areneon/schema/types/v1/belief-config.ts";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import { belief } from "../../opponent-model/src/belief.ts";
import { digest } from "../../opponent-model/src/canonical.ts";
import { SHEET_K, opponentSheet, refusedSheet, sheetRefusalDetail, sheetRefusalOf } from "../../opponent-model/src/sheet.ts";
import { createSheetBuilder, sheetForChannel, type BeliefFeaturesPort } from "../src/belief-features.ts";
import { loadEngine } from "../src/engine.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { checkScenario } from "../src/mechanics-scenario.ts";
import { loadOpenSheetCorpus } from "../src/open-sheet-corpus.ts";
import type { RandomBattleFile } from "../src/random-corpus.ts";
import { SheetBuildError } from "../src/sheet-builders.ts";
import type { TeamVocabulary as BridgeVocabulary } from "../src/team-vocabulary.ts";
import type { TrapLevel } from "../src/trapping-check.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/open-blocks.json");
const active = JSON.parse(readFileSync(join(root, "config/regulation/active.json"), "utf8")) as { format_id: string };
const FORMAT = active.format_id;
const vocabularyFile = JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.json"), "utf8")) as TeamVocabulary;
const vocabularyHash = (JSON.parse(readFileSync(join(root, "fixtures/showdown", FORMAT, "team-vocabulary.summary.json"), "utf8")) as { vocabulary_hash: string }).vocabulary_hash;
const vocabulary = { ...vocabularyFile, vocabulary_hash: vocabularyHash, shown_species: shownSpecies(FORMAT) };
const PRIOR_NAME = basename(closedSheetFiles(root, FORMAT).generator_prior_file);
const prior = JSON.parse(readFileSync(join(root, "config/opponent-model", FORMAT, PRIOR_NAME), "utf8")) as UsagePrior;
const CONFIG_NAME = "belief.v2.json";
const config = JSON.parse(readFileSync(join(root, "config/opponent-model", FORMAT, CONFIG_NAME), "utf8")) as BeliefConfig;
/** The belief's feature set hash in these records: any fixed SHA-256 (the real one comes from the run's configuration). */
const BLOCK_HASH = "d".repeat(64);

/** What the trapping check observed at a request and every answer it gave, per candidate (`species|ability|item`). */
interface TrapRecord {
  observed: readonly TrapLevel[];
  shows: Record<string, readonly TrapLevel[]>;
}

type Outcome = { line: number; sha256: string; refusal: string | null; trap: TrapRecord | null } | { line: number; error: string };

const engine = loadEngine();
const scenario_id = checkScenario(engine, loadMechanicsConfig(FORMAT));

function reference(file: RandomBattleFile, player: "p1" | "p2"): { player: string; outcomes: Outcome[] } {
  const lines = file.channels[player].lines;
  const outcomes: Outcome[] = [];
  lines.forEach((text, line) => {
    if (!text.startsWith("|request|") || text.startsWith("|request|null")) return;
    // What the port saw of this request: the refusal of the belief (if any) and the check's answers.
    const seen: { trap: TrapRecord | null; refusal: string | null } = { trap: null, refusal: null };
    const port: BeliefFeaturesPort = {
      identity_hash: "0".repeat(64),
      features_hash: BLOCK_HASH,
      prior_hash: "0".repeat(64),
      belief_config_hash: "0".repeat(64),
      prior_format_id: prior.format_id,
      k: SHEET_K,
      sheet({ opponent, flags, trapping }) {
        const record: TrapRecord | null = trapping === null || trapping === undefined ? null : { observed: trapping.observed, shows: {} };
        seen.trap = record;
        const recording =
          trapping === null || trapping === undefined || record === null
            ? null
            : {
                observed: trapping.observed,
                shows(candidate: { species: string; ability: string; item: string | null }): readonly TrapLevel[] {
                  const answer = trapping.shows(candidate);
                  record.shows[`${candidate.species}|${candidate.ability}|${candidate.item ?? ""}`] = answer;
                  return answer;
                },
              };
        try {
          const block = opponentSheet(belief({ prior, vocabulary, config, opponent, flags, trapping: recording }), opponent, BLOCK_HASH, SHEET_K);
          // A refusal the block itself carries (an identity-hiding member unsettled at a shown position) is a refusal too.
          if (block.source.refusal !== undefined) seen.refusal = block.source.refusal;
          return block;
        } catch (error) {
          const code = sheetRefusalOf(error);
          if (code === null) throw error;
          seen.refusal = code;
          const detail = sheetRefusalDetail(error);
          return detail === null ? refusedSheet(opponent, code, BLOCK_HASH) : { ...refusedSheet(opponent, code, BLOCK_HASH), refusal_detail: detail };
        }
      },
    };
    const builder = createSheetBuilder({ engine, vocabulary: vocabulary as unknown as BridgeVocabulary, port, scenario_id }, "open");
    try {
      const block = sheetForChannel(builder, { player, lines: lines.slice(0, line + 1), team: file.teams[player] });
      outcomes.push({ line, sha256: digest(block), refusal: seen.refusal, trap: seen.trap });
    } catch (error) {
      if (!(error instanceof SheetBuildError)) throw error;
      outcomes.push({ line, error: error.message });
    }
  });
  return { player, outcomes };
}

export function build(): unknown {
  return {
    prior: PRIOR_NAME,
    config: CONFIG_NAME,
    block_hash: BLOCK_HASH,
    battles: loadOpenSheetCorpus().map((file) => ({ id: file.id, seats: (["p1", "p2"] as const).map((player) => reference(file, player)) })),
  };
}

const text = `${JSON.stringify(build(), null, 1)}\n`;
if (process.argv.includes("--check")) {
  if (readFileSync(OUT, "utf8") !== text) {
    process.stderr.write("fixtures/native-loop/open-blocks.json is not what the builder gives: regenerate it\n");
    process.exit(1);
  }
} else {
  writeFileSync(OUT, text);
}
