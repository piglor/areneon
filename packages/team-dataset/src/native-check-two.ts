// The result of the check of a run's native engine with the run's own model (`NativeCheckResult`), from the battles that model played: every
// battle of the range is the pair's (`OWN_MODEL_MIXES`), and every one is accounted for. Counts, hashes and fixed words only; whether it is
// a pass is the training loop's question of the versioned rule (`record-check`).
import { type InteractionClasses, classesHash } from "@areneon/differential/battle";
import { type Json, MAX_LISTED_DIFFERENCES, type NativeCheckResult, readNativeCheckResult, sha256Jcs } from "@areneon/differential";
import { NATIVE_BATTLE_FORMAT } from "@areneon/native-engine-bridge";
import type { FreshMix } from "./differential-battle.ts";
import { type CampaignBattle, CampaignError, campaignItems, type CampaignLine, campaignSeed, type CampaignSource, comparedSteps, isUnplayable, pairBlocks, type UnplayableBattle } from "./native-campaign.ts";
import type { NativeCheckRule } from "./native-check-rule.ts";

/** The mixes of the check's battles: the run's own model plays all of them, so no scripted battle is played twice. */
export const OWN_MODEL_MIXES: readonly FreshMix[] = ["pair"];

export interface OwnModelCheckInput {
  rule: NativeCheckRule;
  source: CampaignSource;
  /** The lines of all shards, in any order. */
  lines: readonly CampaignLine[];
  first: number;
  /** The last battle that was declared before the first was played. */
  declared_last: number;
  /** The last battle played: above the declared one only where steps had to be added. */
  last: number;
  classes: InteractionClasses;
  showdown_commit: string;
  /** The ledger the run started with. */
  admission_hash: string;
  campaign_commit: string;
  team_dataset_hash: string;
  verify(b: CampaignBattle): void;
  verifyUnplayable(b: UnplayableBattle): void;
}

/** What was active in the differing step of each differing battle: how many of them each entity was in, and the lowest. `differing` is sorted by index. */
function differingEntities(differing: readonly CampaignBattle[]): NativeCheckResult["differing_entities"] {
  const rows = new Map<string, { battles: number; first_index: number }>();
  for (const b of differing) {
    for (const id of campaignItems(b, 0).at(-1)?.entities ?? []) {
      const row = rows.get(id) ?? { battles: 0, first_index: b.index };
      rows.set(id, { ...row, battles: row.battles + 1 });
    }
  }
  return [...rows].map(([id, row]) => ({ id, ...row })).sort((a, b) => (a.id < b.id ? -1 : 1));
}

export function ownModelCheckResult(input: OwnModelCheckInput): NativeCheckResult {
  const { rule, source, first, declared_last, last, classes } = input;
  const pair = source.actor_mix?.pair;
  if (pair === undefined || source.actor_mix?.mixes.join() !== OWN_MODEL_MIXES.join()) throw new CampaignError("the check with the run's own model takes battles that model alone played");
  const lines = [...input.lines].sort((a, b) => a.index - b.index);
  if (lines.length !== last - first + 1 || lines.some((b, i) => b.index !== first + i)) throw new CampaignError(`the shards do not hold battles ${first} to ${last} without a gap`);
  const unplayable = lines.filter(isUnplayable);
  const compared = lines.filter((b): b is CampaignBattle => !isUnplayable(b));
  for (const b of unplayable) input.verifyUnplayable(b);
  for (const b of compared) input.verify(b);
  const blocks = pairBlocks(rule, source, lines);
  const steps = (battles: readonly CampaignBattle[]): number => battles.reduce((n, b) => n + comparedSteps(b), 0);
  const { open_format } = source.actor_mix as { open_format?: string };
  const isOpen = (b: CampaignBattle): boolean => open_format !== undefined && b.format_id === open_format;
  const group = (battles: readonly CampaignBattle[]) => ({ battles: battles.length, steps: steps(battles) });
  const perClass = new Map(classes.classes.map((c) => [c.id as string, 0]));
  for (const b of compared) {
    for (const id of b.classes.slice(0, comparedSteps(b)).flat()) {
      const n = perClass.get(id);
      if (n === undefined) throw new CampaignError("a step shows a class the classes file does not have");
      perClass.set(id, n + 1);
    }
  }
  const differing = compared.filter((b) => b.difference !== null);
  return readNativeCheckResult({
    schema_version: 1,
    data_class: "synthetic",
    check: 2,
    engine: { backend_commit: source.fork_commit, backend_format: NATIVE_BATTLE_FORMAT, showdown_commit: input.showdown_commit, admission_hash: input.admission_hash },
    checkpoint: {
      generation: pair.generation,
      preview: pair.checkpoints.preview,
      battle: pair.checkpoints.battle,
      policy_id: pair.policy_id,
      run_config_hash: pair.run_config_hash,
      encoder_version: pair.encoder_version,
      ...(pair.sheet_hash === undefined ? {} : { sheet_hash: pair.sheet_hash }),
    },
    corpus: {
      campaign_commit: input.campaign_commit,
      campaign_seed: campaignSeed({ backend_commit: source.fork_commit }),
      first_index: first,
      declared_last_index: declared_last,
      last_index: last,
      extra_steps: steps(compared.filter((b) => b.index > declared_last)),
      max_turns: source.max_turns,
      closed_format_id: source.format_id,
      ...(open_format === undefined ? {} : { open_format_id: open_format }),
      team_dataset_hash: input.team_dataset_hash,
      pool_hash: source.pool_hash,
      rule_hash: sha256Jcs(rule as unknown as Json),
      interaction_classes_hash: classesHash(classes),
      shown_species_hash: source.shown_species,
    },
    closed: group(compared.filter((b) => !isOpen(b))),
    open: group(compared.filter(isOpen)),
    sheet_blocks: { read: blocks?.requests ?? 0, refused: blocks?.refused ?? 0 },
    modes: ["forced", "natural"],
    classes: [...perClass].map(([id, n]) => ({ id, steps: n })).sort((a, b) => (a.id < b.id ? -1 : 1)),
    unplayable: unplayable.map((b) => ({ index: b.index, word: b.unplayable.engine_error })),
    differing_battles: differing.length,
    differing_entities: differingEntities(differing),
    differences: differing.slice(0, MAX_LISTED_DIFFERENCES).flatMap(({ index, difference: d }) => (d === null ? [] : [{ index, step: d.step, mode: d.mode, kind: d.kind, seat: d.seat }])),
  });
}
