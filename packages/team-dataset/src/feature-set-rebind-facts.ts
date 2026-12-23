// What one Showdown pin says about a candidate feature set (the facts step of the feature-set rebind, Redmine #1636): the identity
// the set hashes, and the rows built over a fixed corpus of decisions, as digests. It imports only what both pins' checkouts export
// (a namespace read for the checked read of the set), so the same file runs in a checkout of the old pin; the comparison and the
// record are `feature-set-rebind-verify.ts`, which only the new checkout runs.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import * as bridge from "@areneon/showdown-bridge";
import type { Engine, FeatureConfigs, Player, PokemonSet, RandomBattleFile, TrainingRunConfig } from "@areneon/showdown-bridge";

const BATTLE_FILE = /^b\d+\.json$/;

/** How a checkout reads the set a run config names, without checking its hash (the old pin's checkout reads it with its checked read). */
export type SetupReader = (engine: Engine, config: TrainingRunConfig) => { configs: FeatureConfigs } | undefined;

/** One pin's facts. `decisions` is in corpus order; a refused build is its error code (it must refuse alike under both pins). */
export interface PinFacts {
  schema_version: 1;
  showdown_commit: string;
  engine_data_hash: string;
  feature_set: string;
  named_hash: string;
  computed_hash: string;
  identity: Record<string, unknown>;
  corpus: { id: string; decisions: number }[];
  corpus_digest: string;
  decisions: { id: string; digest: string; revive: boolean }[];
}

type Recorded = typeof bridge.withRecordedSwitches;
/**
 * An older pin's checkout has no such export: there the request is listed as it stands. The corpora hold no own switch that
 * waits at a forced switch, so both checkouts list alike; if one ever does, the two pins' digests differ and the check says so.
 */
const recorded = (bridge as { withRecordedSwitches?: Recorded }).withRecordedSwitches ?? (((request) => request) as Recorded);

const sha256 = (data: string | Buffer): string => createHash("sha256").update(data).digest("hex");

/** The corpora of a repository root: the committed battle directories and the two single-battle revival fixtures. */
export function corpusSources(root: string, format: string): { id: string; files: string[] }[] {
  const base = join(root, "fixtures/showdown", format);
  const dir = (id: string, rel: string): { id: string; files: string[] } => ({ id, files: readdirSync(join(base, rel)).filter((n) => BATTLE_FILE.test(n)).sort().map((n) => join(base, rel, n)) });
  return [dir("random", "random"), dir("search-fidelity", "search-fidelity"), dir("unavailable", "unavailable"), { id: "revival", files: [join(base, "revival/battle.json")] }, { id: "revival-attacked", files: [join(base, "revival-attacked/battle.json")] }];
}

/** SHA-256 over every corpus's name and file bytes: the corpus the two pins must have read alike. */
export function corpusDigestOf(sources: readonly { id: string; files: string[] }[]): string {
  return sha256(JSON.stringify(sources.map((c) => [c.id, c.files.map((f) => [f.split("/").pop(), sha256(readFileSync(f))])])));
}

const revived = (lines: readonly string[]): boolean => lines.some((l) => l.startsWith("|move|") && l.includes("Revival Blessing"));

/**
 * The facts of the pin `engine` is: the set the run config names, computed unchecked (a checkout that refuses the named hash still
 * says what it computes), its identity, and the rows of every decision of the corpora of `corpusRoot`, as digests of their JSON.
 */
export function collectFacts(engine: Engine, runConfig: unknown, format: string, corpusRoot: string, limit = Number.POSITIVE_INFINITY, read: SetupReader = bridge.computedFeatureSetup as SetupReader): PinFacts {
  const config = bridge.readTrainingRunConfig(runConfig as never);
  const named = (config.model.encoder.options as { candidate_features?: { feature_set: string; feature_set_hash: string } } | undefined)?.candidate_features;
  if (named === undefined) throw new Error("the run config names no candidate feature set");
  const setup = read(engine, config);
  const configs = (setup as { configs: FeatureConfigs }).configs;
  const set = bridge.featureSetOf(configs);
  const identity = bridge.featureSetIdentity(engine, configs, set);
  const computed = bridge.featureSetHash(identity);
  const sources = corpusSources(corpusRoot, format).map((c) => ({ ...c, files: c.files.slice(0, limit) }));
  const decisions: PinFacts["decisions"] = [];
  const corpus: PinFacts["corpus"] = [];
  for (const source of sources) {
    const before = decisions.length;
    for (const file of source.files) {
      const battle = JSON.parse(readFileSync(file, "utf8")) as RandomBattleFile;
      for (const player of ["p1", "p2"] as Player[]) {
        const lines = battle.channels[player].lines;
        const team = battle.teams[player] as PokemonSet[];
        const memo = bridge.createFeatureMemo();
        lines.forEach((line, i) => {
          if (!line.startsWith("|request|")) return;
          const decoded = bridge.decodeRequest(line.slice("|request|".length));
          if (decoded.phase === "wait") return;
          const candidates = bridge.enumerateCandidates(recorded(decoded, lines, i)).candidates.map(({ choice, pending }) => ({ choice, pending }));
          const channel = bridge.playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: lines.slice(0, i + 1) });
          const features = bridge.buildFeatures(engine, configs, channel, team, candidates, memo, set) as { feature_set: string; rows: unknown };
          const digest = sha256(bridge.jcs({ feature_set: features.feature_set, rows: features.rows } as never));
          decisions.push({ id: `${source.id}|${file.split("/").pop()}|${player}|${i}`, digest, revive: revived(lines.slice(0, i + 1)) });
        });
      }
    }
    corpus.push({ id: source.id, decisions: decisions.length - before });
  }
  return {
    schema_version: 1,
    showdown_commit: engine.commit,
    engine_data_hash: bridge.engineDataHash(bridge.readEngineDataAny(JSON.parse(readFileSync(fileURLToPath(new URL(`../../../fixtures/showdown/${format}/engine-data.json`, import.meta.url)), "utf8")))),
    feature_set: set,
    named_hash: named.feature_set_hash,
    computed_hash: computed,
    identity: identity as unknown as Record<string, unknown>,
    corpus,
    corpus_digest: corpusDigestOf(sources),
    decisions,
  };
}
