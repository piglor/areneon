// The composition root of the search's opponent worlds (ADR-026 section 3, slice B; ADR-025 sections 4 and 10).
// It joins the opponent model (`packages/opponent-model`, engine-free), the pinned engine's set legality (the
// bridge) and the generator's own spread routine (this package) into the bridge's `WorldSamplePort`: the belief
// of the reader's opponent half, then draws BY INDEX through ADR-025's `sample` over `worldStream(stream, index)`
// (the stream `sampleWorlds` gives world `index`). There is one sampler, in the model; this file adds none.
//
// Two prior arms through the same `sample`. Primary: the committed `generator-matched` prior, for opponents the
// `uniform-v1` generator drew (labelled as an upper bound for this evaluation). Secondary: the committed
// `role-sets` prior, whose fill is the primary prior (checked by hash) and whose table is the golden role-set
// table (checked by hash). A prior of another format is refused by `readUsagePrior` against the vocabulary
// (review finding N10: never the M-C prior silently after a pin bump); a prior not derived from the committed generator config
// and a role-sets prior over another fill or table are refused (`SearchWorldsError`).

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { belief, beliefIdentityHash, createSampler, type SetLegality, shownSpeciesPart, worldStream } from "@areneon/opponent-model";
import { shownSpecies } from "../../public-state/src/index.ts";
import {
  beliefConfigHash,
  evidenceCheckFormats,
  createSetLegality,
  type Engine,
  GENERATOR_MATCHED_LABEL,
  generatorConfigHash,
  type PriorKind,
  readBeliefConfig,
  readEngineData,
  readRoleSetTable,
  readTeamGeneratorConfig,
  readUsagePrior,
  refusalCode,
  roleSetTableHash,
  ROLE_SETS_LABEL,
  teamVocabularyHash,
  type TeamVocabulary,
  usagePriorHash,
  type VersionManifest,
  type WorldSamplePort,
} from "@areneon/showdown-bridge";
import { generatorSpreadSampler } from "./spread-sampler.ts";

const REPO_ROOT = fileURLToPath(new URL("../../..", import.meta.url));

export class SearchWorldsError extends Error {
  override name = "SearchWorldsError";
}

/** The committed files an arm is built from. Tests pass other directories. */
export interface SearchWorldsFiles {
  /** `config/opponent-model/<format>`: the two prior records, `belief.v1.json` and `belief.v2.json`. */
  readonly model_dir: string;
  readonly generator_prior_file: string;
  readonly role_sets_prior_file: string;
  /** `config/teams/<format>/generator.json`. */
  readonly generator_file: string;
  /** The golden engine-data table the generator config is read against. */
  readonly engine_data_file: string;
  /** The golden role-set table. */
  readonly role_sets_file: string;
}

export const searchWorldsFiles = (formatId: string): SearchWorldsFiles => {
  const model_dir = join(REPO_ROOT, "config", "opponent-model", formatId);
  return {
    model_dir,
    generator_prior_file: join(model_dir, "generator-matched.uniform-v1.a2eddd7d.json"),
    role_sets_prior_file: join(model_dir, "role-sets.fill-uniform-v1.a2eddd7d.json"),
    generator_file: join(REPO_ROOT, "config", "teams", formatId, "generator.json"),
    engine_data_file: join(REPO_ROOT, "fixtures", "showdown", formatId, "engine-data.json"),
    role_sets_file: join(REPO_ROOT, "fixtures", "showdown", formatId, "role-sets.json"),
  };
};

export interface SearchWorldsContext {
  readonly engine: Engine;
  readonly vocabulary: TeamVocabulary;
  /** SHA-256 of the public-state reader's file (a part of the belief identity). */
  readonly reader_sha256: string;
  readonly manifest: VersionManifest;
  readonly arm: PriorKind;
}

const json = (file: string): unknown => JSON.parse(readFileSync(file, "utf8")) as unknown;

/** What an arm is built from, shared by the world port and the full-team port (`opponent-teams.ts`). */
export interface ArmParts {
  readonly prior: ReturnType<typeof readUsagePrior>;
  readonly view: TeamVocabulary & { readonly vocabulary_hash: string; readonly shown_species: Readonly<Record<string, string>> };
  readonly beliefConfig: ReturnType<typeof readBeliefConfig>;
  readonly sampler: ReturnType<typeof createSampler>;
  readonly prior_hash: string;
  readonly belief_config_hash: string;
  readonly identity_hash: string;
}

/** The belief config of the world and full-team ports (no support floor: the identity every run that used them holds). */
export const BELIEF_CONFIG_FILE = "belief.v1.json";
/** The belief config of the opponent sheet block (`createBeliefFeatures`): `belief.v1.json` and a support floor, so a sheet value the prior lacks is still explained. */
export const SHEET_BELIEF_CONFIG_FILE = "belief.v2.json";

/**
 * The belief's view of a team vocabulary: the record, its hash and the engine's shown-species table of its format (a missing
 * table is a `ShownSpeciesError`: a view never leaves the hidden formes out).
 */
export function beliefView(vocabulary: TeamVocabulary): TeamVocabulary & { readonly vocabulary_hash: string; readonly shown_species: Readonly<Record<string, string>> } {
  return { ...vocabulary, vocabulary_hash: teamVocabularyHash(vocabulary), shown_species: shownSpecies(vocabulary.format_id) };
}

export function armParts(context: SearchWorldsContext, files: SearchWorldsFiles = searchWorldsFiles(context.vocabulary.format_id), legality?: SetLegality, configFile: string = BELIEF_CONFIG_FILE): ArmParts {
  const { engine, vocabulary, reader_sha256, manifest, arm } = context;
  const generator = readTeamGeneratorConfig(json(files.generator_file), readEngineData(json(files.engine_data_file)));
  const matched = readUsagePrior(json(files.generator_prior_file), vocabulary);
  if (matched.source.kind !== "generator-matched" || matched.source.generator_config_hash !== generatorConfigHash(generator)) {
    throw new SearchWorldsError("the generator-matched prior was not derived from the committed generator config");
  }
  let prior = matched;
  if (arm === "role-sets") {
    prior = readUsagePrior(json(files.role_sets_prior_file), vocabulary);
    if (prior.source.kind !== "role-sets") throw new SearchWorldsError("the role-sets prior record is not of kind role-sets");
    if (prior.source.fill_prior_hash !== usagePriorHash(matched)) throw new SearchWorldsError("the role-sets prior was filled from another prior than the committed generator-matched one");
    if (prior.source.role_set_table_hash !== roleSetTableHash(readRoleSetTable(json(files.role_sets_file), vocabulary))) throw new SearchWorldsError("the role-sets prior was not derived from the committed role-set table");
  }
  const beliefConfig = readBeliefConfig(json(join(files.model_dir, configFile)), vocabulary);
  const prior_hash = usagePriorHash(prior);
  const belief_config_hash = beliefConfigHash(beliefConfig);
  const view = beliefView(vocabulary);
  const { vocabulary_hash } = view;
  const sampler = createSampler({ legality: legality ?? createSetLegality({ engine, vocabulary }), spreads: generatorSpreadSampler(vocabulary, generator) });
  return { prior, view, beliefConfig, sampler, prior_hash, belief_config_hash, identity_hash: beliefIdentityHash({ prior_hash, belief_config_hash, vocabulary_hash, reader_sha256, version_manifest: manifest, ...evidenceCheckFormats(beliefConfig), ...shownSpeciesPart(prior, view.shown_species) }) };
}

export function createSearchWorlds(context: SearchWorldsContext, files: SearchWorldsFiles = searchWorldsFiles(context.vocabulary.format_id)): WorldSamplePort {
  const { arm } = context;
  const { prior, view, beliefConfig, sampler, prior_hash, belief_config_hash, identity_hash } = armParts(context, files);
  return {
    identity_hash,
    prior_hash,
    belief_config_hash,
    prior_format_id: prior.format_id,
    prior_kind: arm,
    prior_label: arm === "generator-matched" ? GENERATOR_MATCHED_LABEL : ROLE_SETS_LABEL,
    open({ opponent, flags, trapping }) {
      let computed;
      try {
        computed = belief({ prior, vocabulary: view, config: beliefConfig, opponent, flags, trapping });
      } catch (error) {
        const code = refusalCode(error);
        if (code === null) throw error;
        return { kind: "refused", code };
      }
      return { kind: "source", source: { draw: (stream, index) => sampler.sample(computed, worldStream(stream, index)) } };
    },
  };
}
