// The record that a change of the mechanics queries leaves the older feature sets alone: for the committed battles below, per seat and
// feature set, the set's hash and digests of what the builder asked the probe, what the probe answered and the features it built.
//
// The battles are ones where a move that ends a screen (Brick Break and its like) is priced into a side with that screen up, the case an
// added step before the damage would change first. `probe-damage/4` and `probe-damage-sheet/1` are not in the record: their rows may move.
//
// The same is recorded for the scripted opponent (`damage-aware`): the identity of every record version, and what v1 and v3 ask, are answered
// and choose in whole games. And all of it twice: for the active regulation on the pinned engine, and for Regulation M-C on the frozen engine
// its runs were played on (`make sample-engine`), whose records must stay what they are. What reads the opponent belief (`probe-damage/3`,
// `probe-damage-belief/1`, the scripted opponent's v2) moves with `BELIEF_FORMAT` and with nothing else: make the record again then, and hold
// that the rest of it is unchanged.
//
// Usage: node packages/team-dataset/scripts/feature-set-bytes.ts [<format>] > fixtures/mechanics/<format>/feature-set-bytes.json
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  ACTIVE_FORMAT,
  BELIEF_THREATS_PER_FOE,
  createFeatureMemo,
  decodeRequest,
  enumerateCandidates,
  type FeatureConfigs,
  featureSetHash,
  featureSetIdentity,
  loadEngine,
  loadMechanicsConfig,
  loadRulesSnapshot,
  playerChannel,
  resolveFormat,
  type RulesSnapshot,
  withoutTurnChoice,
} from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { damageAwareActor } from "../../showdown-bridge/src/damage-aware-actor.ts";
import { type DamageAwareConfig, type DamageAwareConfigV2, readDamageAwareConfig, readDamageAwareConfigV2 } from "../../showdown-bridge/src/damage-aware-config.ts";
import { damageAwareIdentity, damageAwareIdentityHash } from "../../showdown-bridge/src/damage-aware-identity.ts";
import { randomLegalActor } from "../../showdown-bridge/src/random-legal.ts";
import { runBattle } from "../../showdown-bridge/src/runner.ts";
import { loadSampleEngine } from "../../showdown-bridge/src/sample-engine.ts";
import { sampleFormat } from "../../showdown-bridge/src/sample-format.ts";
import { readTeamVocabulary, type TeamVocabulary } from "../../showdown-bridge/src/team-vocabulary.ts";
import { type Json, jcs } from "../../showdown-bridge/src/canonical-json.ts";
import type { Engine, PokemonSet } from "../../showdown-bridge/src/engine.ts";
import { buildFeatures } from "../../showdown-bridge/src/feature-build.ts";
import { withMoveOutcome } from "../../showdown-bridge/src/mechanics-config.ts";
import { probeMechanics } from "../../showdown-bridge/src/mechanics-probe.ts";
import type { ParsedMechanicsQuery } from "../../showdown-bridge/src/mechanics-query.ts";
import { loadOutcomeConfig } from "../../showdown-bridge/src/outcome-config.ts";
import { sha256Hex } from "../../showdown-bridge/src/rules.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { createBeliefWorlds } from "../src/damage-aware-worlds.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
export const SETS = ["probe-damage/1", "probe-damage/2", "probe-damage/3", "probe-damage-belief/1", "probe-outcome/1"] as const;
export type SetId = (typeof SETS)[number];
const SCREEN_BREAKERS = new Set(["brickbreak", "psychicfangs", "ragingbull"]);

export interface SetRecord {
  file: string;
  seat: "p1" | "p2";
  feature_set: SetId;
  feature_set_hash: string;
  decisions: number;
  queries: number;
  /** The damage queries of a screen-ending move into a side with Reflect or Aurora Veil up. */
  breakers_into_screens: number;
  queries_sha256: string;
  answers_sha256: string;
  features_sha256: string;
}

const digest = (value: unknown): string => sha256Hex(jcs(value as Json));

/** A regulation with the engine and the records its runs use. */
export interface Regulation {
  format: string;
  engine: Engine;
  snapshot: RulesSnapshot;
  vocabulary: TeamVocabulary;
  files: string[];
  /** The sets that have a hash in the regulation. */
  sets: readonly SetId[];
  /** The ones of them whose features this code builds for the regulation; of the others only the hash is held. */
  built: readonly SetId[];
  /** The `damage-aware` record of a version. */
  record: (version: string) => unknown;
}

const json = (path: string): unknown => JSON.parse(readFileSync(join(root, path), "utf8"));
function regulation(format: string, engine: Engine, battles: string[], sets: readonly SetId[], built: readonly SetId[], suffix: (version: string) => string): Regulation {
  return {
    format,
    engine,
    snapshot: loadRulesSnapshot(engine.commit),
    vocabulary: readTeamVocabulary(json(`fixtures/showdown/${format}/team-vocabulary.json`)),
    files: battles.map((id) => `fixtures/showdown/${format}/search-fidelity/${id}.json`),
    sets,
    built,
    record: (version) => json(`config/baselines/damage-aware.${version}${suffix(version)}.json`),
  };
}

const kept = new Map<string, Regulation>();
/** The regulation of a format: the active one, or M-C, which has no closed-sheet belief record (`probe-damage/3`) and whose engine tables for
 * building `probe-outcome/1` are no longer loaded. */
export function regulationOf(format: string): Regulation {
  const known = kept.get(format);
  if (known !== undefined) return known;
  const made =
    format === ACTIVE_FORMAT
      ? regulation(format, loadEngine(), ["b17", "b28", "b187"], SETS, SETS, () => ".a2eddd7d")
      : regulation(sampleFormat(), loadSampleEngine(), ["b07", "b102", "b62"], SETS.filter((set) => set !== "probe-damage/3"), ["probe-damage/1", "probe-damage/2", "probe-damage-belief/1"], (version) => (version === "v2" ? ".27c735b6" : ""));
  if (made.format !== format) throw new RangeError(`no record is made for ${format}`);
  kept.set(format, made);
  return made;
}

function configsOf(of: Regulation, set: SetId): FeatureConfigs {
  const { engine, snapshot, vocabulary, format } = of;
  const reader = { engine, vocabulary, reader_sha256: readerSha256(), manifest: resolveFormat(engine, format, snapshot).manifest };
  const mechanics = loadMechanicsConfig(format);
  const base: FeatureConfigs = { vocabulary, config: readDamageAwareConfig(of.record("v1"), vocabulary), mechanics, snapshot, data_class: "synthetic", feature_set: set };
  if (set === "probe-damage/3") return { ...base, belief_threats: { port: createBeliefFeatures(reader), per_foe: BELIEF_THREATS_PER_FOE } };
  if (set === "probe-damage-belief/1") {
    const config: DamageAwareConfigV2 = readDamageAwareConfigV2(of.record("v2"), vocabulary);
    return { ...base, belief: { port: createBeliefWorlds({ ...reader, config }), worlds: config.assumed_set.worlds } };
  }
  if (set === "probe-outcome/1") return { ...base, mechanics: withMoveOutcome(mechanics), outcome: { config: loadOutcomeConfig(format) } };
  return base;
}

const breaksScreen = ({ query }: ParsedMechanicsQuery): boolean =>
  query.kind === "damage" && SCREEN_BREAKERS.has(query.move) && (query.state.sides[1].reflect || query.state.sides[1].aurora_veil);

/** The probe, noting each query (as `asked` gives it) and its answer. */
const recording =
  (queries: unknown[], answers: unknown[], asked: (query: ParsedMechanicsQuery) => ParsedMechanicsQuery = (query) => query): typeof probeMechanics =>
  (context, given) => {
    const query = asked(given);
    queries.push(query);
    try {
      const outcome = probeMechanics(context, query);
      answers.push(outcome.result);
      return outcome;
    } catch (error) {
      answers.push({ refused: (error as Error).message });
      throw error;
    }
  };

export const setHash = (of: Regulation, set: SetId): string => featureSetHash(featureSetIdentity(of.engine, configsOf(of, set), set));

/** The record of one seat under one set. `asked` maps a query to the one that is recorded and asked (the tests' negative control). */
export function setRecord(of: Regulation, file: string, seat: "p1" | "p2", set: SetId, asked: (query: ParsedMechanicsQuery) => ParsedMechanicsQuery = (query) => query): SetRecord {
  const battle = JSON.parse(readFileSync(join(root, file), "utf8")) as { channels: Record<string, { lines: string[] }>; teams: Record<string, PokemonSet[]> };
  const lines = battle.channels[seat]?.lines as string[];
  const team = battle.teams[seat] as PokemonSet[];
  const queries: unknown[] = [];
  const answers: unknown[] = [];
  let breakers = 0;
  const configs: FeatureConfigs = {
    ...configsOf(of, set),
    probe: recording(queries, answers, (given) => {
      const query = asked(given);
      if (breaksScreen(query)) breakers += 1;
      return query;
    }),
  };
  const memo = createFeatureMemo();
  const features: unknown[] = [];
  for (const [index, line] of lines.entries()) {
    if (!line.startsWith("|request|")) continue;
    const request = decodeRequest(line.slice("|request|".length));
    if (request.phase !== "move") continue;
    const candidates = enumerateCandidates(withoutTurnChoice(request)).candidates.map(({ choice, pending }) => ({ choice, pending }));
    const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines: lines.slice(0, index + 1) });
    try {
      features.push(buildFeatures(of.engine, configs, channel, team, candidates, memo, set));
    } catch (error) {
      features.push({ refused: (error as Error).message });
    }
  }
  return {
    file,
    seat,
    feature_set: set,
    feature_set_hash: setHash(of, set),
    decisions: features.length,
    queries: queries.length,
    breakers_into_screens: breakers,
    queries_sha256: digest(queries),
    answers_sha256: digest(answers),
    features_sha256: digest(features),
  };
}

/** The scripted opponent's versions: a v2 record names a belief, those from v5 on read the outcome config. */
export const VERSIONS = ["v1", "v2", "v3", "v4", "v5", "v6", "v7"] as const;

/** The identity of a version of the scripted opponent, as its records give it. */
export function opponentIdentity(of: Regulation, version: string): string {
  const { engine, snapshot, vocabulary, format } = of;
  const manifest = resolveFormat(engine, format, snapshot).manifest;
  const reader_sha256 = readerSha256();
  if (version === "v2") {
    const config = readDamageAwareConfigV2(of.record(version), vocabulary);
    const belief = createBeliefWorlds({ engine, vocabulary, config, reader_sha256, manifest });
    return damageAwareIdentityHash(damageAwareIdentity({ config, mechanics: loadMechanicsConfig(format), manifest, reader_sha256, belief_identity_hash: belief.identity_hash }));
  }
  const config: DamageAwareConfig = readDamageAwareConfig(of.record(version), vocabulary);
  const scaling = config.success_scaling !== undefined;
  const mechanics = scaling ? withMoveOutcome(loadMechanicsConfig(format)) : loadMechanicsConfig(format);
  return damageAwareIdentityHash(damageAwareIdentity({ config, mechanics, manifest, reader_sha256, ...(scaling ? { outcome_config: loadOutcomeConfig(format) } : {}) }));
}

export interface GameRecord {
  file: string;
  version: string;
  turns: number;
  queries: number;
  queries_sha256: string;
  answers_sha256: string;
  choices_sha256: string;
}

/** One game of the scripted opponent (`p1`) against a random player, on the teams and the seed of a committed battle. */
export async function gameRecord(of: Regulation, file: string, version: string, asked?: (query: ParsedMechanicsQuery) => ParsedMechanicsQuery): Promise<GameRecord> {
  const { engine, snapshot, vocabulary, format } = of;
  const battle = json(file) as { seed: string; teams: Record<"p1" | "p2", PokemonSet[]> };
  const queries: unknown[] = [];
  const answers: unknown[] = [];
  const actor = damageAwareActor({ engine, vocabulary, config: readDamageAwareConfig(of.record(version), vocabulary), mechanics: loadMechanicsConfig(format), snapshot, data_class: "synthetic", probe: recording(queries, answers, asked) });
  const played = await runBattle({ engine, formatId: format, seed: battle.seed as Parameters<typeof runBattle>[0]["seed"], teams: battle.teams, actors: { p1: actor, p2: randomLegalActor(1) }, maxTurns: 12, snapshot });
  return { file, version, turns: played.turns, queries: queries.length, queries_sha256: digest(queries), answers_sha256: digest(answers), choices_sha256: digest(played.choices.map((one) => one.choice)) };
}

export const PLAYED = ["v1", "v3"] as const;

export interface BytesRecord {
  schema_version: 1;
  data_class: "synthetic";
  engine_commit: string;
  feature_set_hashes: Record<string, string>;
  opponent_identities: Record<string, string>;
  records: SetRecord[];
  opponent_games: GameRecord[];
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const of = regulationOf(process.argv[2] ?? ACTIVE_FORMAT);
  const games: GameRecord[] = [];
  for (const file of of.files) for (const version of PLAYED) games.push(await gameRecord(of, file, version));
  const record: BytesRecord = {
    schema_version: 1,
    data_class: "synthetic",
    engine_commit: of.engine.commit,
    feature_set_hashes: Object.fromEntries(of.sets.map((set) => [set, setHash(of, set)])),
    opponent_identities: Object.fromEntries(VERSIONS.map((version) => [version, opponentIdentity(of, version)])),
    records: of.files.flatMap((file) => (["p1", "p2"] as const).flatMap((seat) => of.built.map((set) => setRecord(of, file, seat, set)))),
    opponent_games: games,
  };
  process.stdout.write(`${JSON.stringify(record, null, 2)}\n`);
}
