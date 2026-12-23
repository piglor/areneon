// The `--sheet-config` file of the native inference service: what its workers build the `opponent_sheet` block from, for one run config. Every
// path is relative to the repository root (the service's `--root`), and `sha256` holds the SHA-256 of every file the workers read, the
// shown-species table beside the vocabulary among them: a worker refuses a file whose bytes are not the ones named here.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { battleBackendOf, type Engine, goldenTeamVocabulary, nativeLedgerPath, resolveFormat, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "./belief-features.ts";
import { REPO_ROOT } from "./fixtures.ts";
import { searchWorldsFiles, SHEET_BELIEF_CONFIG_FILE } from "./search-worlds.ts";

export class NativeSheetConfigError extends Error {
  override name = "NativeSheetConfigError";
}

const FILES = ["prior", "vocabulary", "shown_species", "belief_config", "routing_ledger"] as const;

export interface NativeSheetConfig {
  prior: string;
  vocabulary: string;
  belief_config: string;
  routing_ledger: string;
  /** The belief's feature set hash: the run's `opponent_sheet` option names it, and so do the blocks. */
  features_hash: string;
  sha256: Record<(typeof FILES)[number], string>;
}

/**
 * The sheet configuration of `config`. Refused: a run whose encoder has no `opponent_sheet` option; one that names another belief than the one
 * the native rows compute (the informative closed-sheet belief of this checkout); and one whose native backend was admitted by another ledger
 * than the live one, whose entities the workers would screen its games with.
 */
export function nativeSheetConfig(engine: Engine, config: TrainingRunConfig): NativeSheetConfig {
  const named = config.model.encoder.options?.opponent_sheet;
  if (named === undefined) throw new NativeSheetConfigError("the run's encoder does not read opponent_sheet: its service takes no --sheet-config");
  const { format_id } = config;
  const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, format_id).manifest });
  if (named.feature_set_hash !== features_hash) throw new NativeSheetConfigError("the run names another opponent sheet source than the belief the native rows build their blocks from");
  const files = searchWorldsFiles(format_id);
  const paths = {
    prior: relative(REPO_ROOT, files.generator_prior_file),
    vocabulary: `fixtures/showdown/${format_id}/team-vocabulary.json`,
    shown_species: `fixtures/showdown/${format_id}/shown-species.json`,
    belief_config: relative(REPO_ROOT, join(files.model_dir, SHEET_BELIEF_CONFIG_FILE)),
    routing_ledger: nativeLedgerPath(format_id, "battle-form"),
  };
  const bytes = (path: string): Buffer => readFileSync(join(REPO_ROOT, path));
  const { header } = JSON.parse(bytes(paths.routing_ledger).toString("utf8").split("\n", 1)[0] as string) as { header: { admission_hash: string } };
  if (battleBackendOf(config)?.admission_hash !== header.admission_hash) throw new NativeSheetConfigError("the run's native backend is not the one the live routing ledger admits");
  const { shown_species: _beside, ...members } = paths;
  return { ...members, features_hash, sha256: Object.fromEntries(FILES.map((file) => [file, createHash("sha256").update(bytes(paths[file])).digest("hex")])) as NativeSheetConfig["sha256"] };
}
