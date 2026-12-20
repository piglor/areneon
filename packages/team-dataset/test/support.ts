// What the tests share: the pinned engine and the committed inputs (the golden
// vocabulary of the format and the label set and generator config under
// config/teams/). Loaded once per test file.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  exportEngineData,
  loadEngine,
  readTeamGeneratorConfig,
  readTeamLabelSet,
  readTeamVocabulary,
  readUsageWeightTable,
  resolveFormat,
  rootedWeight,
  teamVocabularyHash,
  usageTableHash,
  type UsageWeightTable,
  type TeamGeneratorConfig,
  type TeamLabelSet,
} from "@areneon/showdown-bridge";
import { Drawer } from "../src/draw.ts";
import { Proposal } from "../src/proposal.ts";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";

export const FORMAT = ACTIVE_FORMAT;
const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
export const CONFIG_DIR = join(ROOT, "config/teams", FORMAT);
export const VOCABULARY_FILE = join(ROOT, "fixtures/showdown", FORMAT, "team-vocabulary.json");

export const engine = loadEngine();
export const format = resolveFormat(engine, FORMAT);
export const table = exportEngineData(engine, FORMAT);
export const vocabulary = readTeamVocabulary(JSON.parse(readFileSync(VOCABULARY_FILE, "utf8")), table);
export const labelSet = readTeamLabelSet(JSON.parse(readFileSync(join(CONFIG_DIR, "labels.json"), "utf8")), table);
export const config = readTeamGeneratorConfig(JSON.parse(readFileSync(join(CONFIG_DIR, "generator.json"), "utf8")), table);

export const KEY = "11".repeat(32);
export const ASSIGNMENT_KEY = "22".repeat(32);

/** The committed config with test-sized numbers (the schema floor of 40,000 pilot draws is for real runs). */
export const small = (change: Partial<TeamGeneratorConfig> = {}): TeamGeneratorConfig => ({
  ...config,
  pilot_draws: 600,
  pilot_min_hits: 3,
  d_max: 6000,
  n_stratum_min: 2,
  ...change,
});

/** Three of the five labels (8 cells, all common): a run that fills its bins in a few hundred draws. */
export const light: TeamLabelSet = { ...labelSet, label_set_id: "coverage-v1-light", labels: labelSet.labels.slice(2) as TeamLabelSet["labels"] };

export const drawerFor = (cfg: TeamGeneratorConfig = small(), key: string = KEY, labels: TeamLabelSet = labelSet): Drawer =>
  new Drawer({ engine, format, proposal: new Proposal(vocabulary, table, cfg), labelSet: labels, generationKey: key });

/**
 * A small usage weight table that reads against the live vocabulary: the format has no recorded usage statistics yet, so this one is built
 * here from the vocabulary alone (the first three roster species, one ability, one item, two moves and one spread each), not from Smogon data.
 */
export function syntheticUsageTable(): { table: UsageWeightTable; hash: string } {
  const roots = { species_root: 2, teammate_root: 2 };
  const usage = [333_334, 333_333, 333_333];
  const species = vocabulary.roster.slice(0, 3).map((entry, i) => {
    const usage_ppm = usage[i] as number;
    const moves = [...entry.moves].sort().slice(0, 2);
    return {
      id: entry.id,
      usage_ppm,
      w_species: rootedWeight(usage_ppm, roots.species_root),
      abilities: { entries: [{ id: entry.abilities[0] as string, ppm: 1_000_000 }], unmapped_ppm: 0 },
      items: { entries: [{ id: vocabulary.items[0] as string, ppm: 1_000_000 }], no_item_ppm: 0, truncated_ppm: 0, unmapped_ppm: 0 },
      moves: { entries: moves.map((id) => ({ id, ppm: 1_000_000 / moves.length })), empty_ppm: 0, truncated_ppm: 0, unmapped_ppm: 0 },
      spreads: { entries: [{ nature: (vocabulary.natures[0] as { id: string }).id, ppm: 1_000_000, stat_points: { atk: 0, def: 0, hp: 0, spa: 0, spd: 0, spe: 0 } }], truncated_ppm: 0, unmapped_ppm: 0 },
      teammates: { entries: [], truncated_ppm: 0, unmapped_ppm: 0 },
    };
  });
  const value = {
    schema_version: 1,
    format_id: vocabulary.format_id,
    engine_data_hash: vocabulary.engine_data_hash,
    vocabulary_hash: teamVocabularyHash(vocabulary),
    month: "2026-12",
    cutoff: 1630,
    number_of_battles: 1,
    unmapped_species_ppm: 0,
    derivation: { k_items: 16, k_moves: 32, k_spreads: 32, k_teammates: 48, script_version: "usage-weights-chaos.v1", ...roots },
    sources: [{ source_id: "synthetic", attribution: "A synthetic test table built from the vocabulary; it holds no Smogon data.", basis: "owner-accepted-risk", basis_reference: "ADR-009 erratum 1", retrieved_at: "2026-12-20T00:00:00Z", sha256: "0".repeat(64), size: 1, url: "https://example.invalid/synthetic" }],
    species,
  };
  const table = readUsageWeightTable(value, vocabulary);
  return { table, hash: usageTableHash(table) };
}
