// Record the TS `damage-aware@v3` actor's decisions on committed corpora as the native port's regression set (ADR-032 L4b, #1588).
// For each battle of each corpus (random-play, unavailable, search-fidelity) the actor plays one seat (alternating) against
// `random-legal`, `pending-first` or itself. Every decision is recorded as the scorer was given it and as the probe answered it
// (`damage-aware-trace.ts`), with the choice and the actor's counts after it. The Rust port replays the record
// (`crates/areneon-loop/tests/damage_aware_regression.rs`) and must reproduce every choice and every count. A regression set
// only: it is drawn from committed corpora, so it is not admission evidence (ADR-030 rule 7).
import { join } from "node:path";
import { damageAwareActor } from "./damage-aware-actor.ts";
import type { DamageAwareConfig } from "./damage-aware-config.ts";
import type { TraceDecision, TraceReply } from "./damage-aware-trace.ts";
import type { Engine } from "./engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "./golden.ts";
import type { MechanicsConfig } from "./mechanics-config.ts";
import { loadRandomCorpus, pendingFirstActor, RANDOM_DIR, UNAVAILABLE_DIR } from "./random-corpus.ts";
import { randomLegalActor } from "./random-legal.ts";
import type { RulesSnapshot } from "./rules.ts";
import { type Actor, type Player, runBattle } from "./runner.ts";
import type { TeamVocabulary } from "./team-vocabulary.ts";

/** Keep only what the scorer reads of an answer: the damage vectors, the crit chance and the target's hit points; the speed order's groups. */
function slim(reply: TraceReply): TraceReply {
  if (reply.k !== "computed") return reply;
  const answer = reply.answer as { kind: string; no_crit?: number[]; crit?: number[]; crit_chance?: unknown; hp_current?: number; groups?: number[][] };
  if (answer.kind === "damage") return { k: "computed", answer: { no_crit: answer.no_crit, crit: answer.crit, crit_chance: answer.crit_chance, hp_current: answer.hp_current } };
  return { k: "computed", answer: { groups: answer.groups } };
}

const OPPONENTS = ["random-legal", "pending-first", "damage-aware"] as const;

export interface RegressionGame {
  corpus: string;
  battle: string;
  seat: Player;
  opponent: string;
  decisions: TraceDecision[];
  counts: unknown;
}

export interface RegressionOptions {
  engine: Engine;
  vocabulary: TeamVocabulary;
  /** The `damage-aware.v3.json` record. */
  config: DamageAwareConfig;
  mechanics: MechanicsConfig;
  snapshot: RulesSnapshot;
  /** Battles taken from the front of each corpus. */
  perCorpus: number;
  maxTurns: number;
  /** Stop starting new games once this many decisions are recorded. */
  maxDecisions?: number;
  /** Record decisions with the trace seam (false: play the same games untraced, for the seam's own test). */
  trace?: boolean;
}

export interface RegressionRecord {
  schema_version: 1;
  kind: "damage-aware-regression";
  data_class: "synthetic";
  policy_id: string;
  format_id: string;
  engine_commit: string;
  max_turns: number;
  decisions: number;
  games: RegressionGame[];
}

/** Play the games and record them. */
export async function recordRegression(options: RegressionOptions): Promise<RegressionRecord> {
  const { engine, vocabulary, config, mechanics, snapshot } = options;
  const corpora = [
    { name: "random", battles: loadRandomCorpus(RANDOM_DIR) },
    { name: "unavailable", battles: loadRandomCorpus(UNAVAILABLE_DIR) },
    { name: "search-fidelity", battles: loadRandomCorpus(join(GOLDEN_DIR, "search-fidelity")) },
  ];
  const games: RegressionGame[] = [];
  let total = 0;
  let ordinal = 0;
  for (const corpus of corpora) {
    for (const battle of corpus.battles.slice(0, options.perCorpus)) {
      if (total >= (options.maxDecisions ?? Number.MAX_SAFE_INTEGER)) break;
      const seat: Player = ordinal % 2 === 0 ? "p1" : "p2";
      const other: Player = seat === "p1" ? "p2" : "p1";
      const opponent = OPPONENTS[ordinal % OPPONENTS.length] as (typeof OPPONENTS)[number];
      ordinal += 1;
      const decisions: TraceDecision[] = [];
      const actor = damageAwareActor({ engine, vocabulary, config, mechanics, snapshot, data_class: "synthetic", ...(options.trace === false ? {} : { trace: { decision: (record) => void decisions.push(record) } }) });
      const foe: Actor =
        opponent === "random-legal"
          ? randomLegalActor(battle.actor_seeds[other])
          : opponent === "pending-first"
            ? pendingFirstActor(battle.actor_seeds[other])
            : damageAwareActor({ engine, vocabulary, config, mechanics, snapshot, data_class: "synthetic" });
      await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: battle.seed, teams: battle.teams, actors: { [seat]: actor, [other]: foe } as Record<Player, Actor>, maxTurns: options.maxTurns, snapshot });
      for (const decision of decisions) decision.asks = decision.asks.map((ask) => ({ ...ask, reply: slim(ask.reply) }));
      games.push({ corpus: corpus.name, battle: battle.id, seat, opponent, decisions, counts: actor.report().counts });
      total += decisions.length;
    }
  }
  return { schema_version: 1, kind: "damage-aware-regression", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: options.maxTurns, decisions: total, games };
}
