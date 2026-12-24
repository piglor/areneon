// The record that a change of the mechanics queries leaves the older feature sets alone: for the committed battles below, per seat and
// feature set, the set's hash and digests of what the builder asked the probe, what the probe answered and the features it built.
//
// The battles are ones where a move that ends a screen (Brick Break and its like) is priced into a side with that screen up, the case an
// added step before the damage would change first. `probe-damage/4` and `probe-damage-sheet/1` are not in the record: their rows may move.
//
// Usage: node packages/team-dataset/scripts/feature-set-bytes.ts > fixtures/mechanics/<format>/feature-set-bytes.json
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
  loadDamageAwareConfig,
  loadDamageAwareConfigV2,
  loadEngine,
  loadMechanicsConfig,
  loadRulesSnapshot,
  playerChannel,
  resolveFormat,
  withoutTurnChoice,
} from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { type Json, jcs } from "../../showdown-bridge/src/canonical-json.ts";
import type { PokemonSet } from "../../showdown-bridge/src/engine.ts";
import { buildFeatures } from "../../showdown-bridge/src/feature-build.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { withMoveOutcome } from "../../showdown-bridge/src/mechanics-config.ts";
import { probeMechanics } from "../../showdown-bridge/src/mechanics-probe.ts";
import type { ParsedMechanicsQuery } from "../../showdown-bridge/src/mechanics-query.ts";
import { loadOutcomeConfig } from "../../showdown-bridge/src/outcome-config.ts";
import { sha256Hex } from "../../showdown-bridge/src/rules.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { createBeliefWorlds } from "../src/damage-aware-worlds.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
export const FILES = ["b17", "b28", "b187"].map((id) => `fixtures/showdown/${ACTIVE_FORMAT}/search-fidelity/${id}.json`);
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

const engine = loadEngine();
const snapshot = loadRulesSnapshot(engine.commit);

function configsOf(set: SetId): FeatureConfigs {
  const vocabulary = goldenTeamVocabulary();
  const reader = { engine, vocabulary, reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT, snapshot).manifest };
  const mechanics = loadMechanicsConfig(ACTIVE_FORMAT);
  const base: FeatureConfigs = { vocabulary, config: loadDamageAwareConfig("v1", vocabulary), mechanics, snapshot, data_class: "synthetic", feature_set: set };
  if (set === "probe-damage/3") return { ...base, belief_threats: { port: createBeliefFeatures(reader), per_foe: BELIEF_THREATS_PER_FOE } };
  if (set === "probe-damage-belief/1") {
    const config = loadDamageAwareConfigV2(vocabulary);
    return { ...base, belief: { port: createBeliefWorlds({ ...reader, config }), worlds: config.assumed_set.worlds } };
  }
  if (set === "probe-outcome/1") return { ...base, mechanics: withMoveOutcome(mechanics), outcome: { config: loadOutcomeConfig(ACTIVE_FORMAT) } };
  return base;
}

const breaksScreen = ({ query }: ParsedMechanicsQuery): boolean =>
  query.kind === "damage" && SCREEN_BREAKERS.has(query.move) && (query.state.sides[1].reflect || query.state.sides[1].aurora_veil);

/** The record of one seat under one set. `asked` maps a query to the one that is recorded and asked (the tests' negative control). */
export function setRecord(file: string, seat: "p1" | "p2", set: SetId, asked: (query: ParsedMechanicsQuery) => ParsedMechanicsQuery = (query) => query): SetRecord {
  const battle = JSON.parse(readFileSync(join(root, file), "utf8")) as { channels: Record<string, { lines: string[] }>; teams: Record<string, PokemonSet[]> };
  const lines = battle.channels[seat]?.lines as string[];
  const team = battle.teams[seat] as PokemonSet[];
  const queries: unknown[] = [];
  const answers: unknown[] = [];
  let breakers = 0;
  const configs: FeatureConfigs = {
    ...configsOf(set),
    probe: (context, given) => {
      const query = asked(given);
      queries.push(query);
      if (breaksScreen(query)) breakers += 1;
      try {
        const outcome = probeMechanics(context, query);
        answers.push(outcome.result);
        return outcome;
      } catch (error) {
        answers.push({ refused: (error as Error).message });
        throw error;
      }
    },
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
      features.push(buildFeatures(engine, configs, channel, team, candidates, memo, set));
    } catch (error) {
      features.push({ refused: (error as Error).message });
    }
  }
  return {
    file,
    seat,
    feature_set: set,
    feature_set_hash: featureSetHash(featureSetIdentity(engine, configs, set)),
    decisions: features.length,
    queries: queries.length,
    breakers_into_screens: breakers,
    queries_sha256: digest(queries),
    answers_sha256: digest(answers),
    features_sha256: digest(features),
  };
}

export const allRecords = (): SetRecord[] => FILES.flatMap((file) => (["p1", "p2"] as const).flatMap((seat) => SETS.map((set) => setRecord(file, seat, set))));

if (import.meta.url === `file://${process.argv[1]}`) {
  process.stdout.write(`${JSON.stringify({ schema_version: 1, data_class: "synthetic", engine_commit: engine.commit, records: allRecords() }, null, 2)}\n`);
}
