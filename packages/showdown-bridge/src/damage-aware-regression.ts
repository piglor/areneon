// Record the TS `damage-aware@v3` actor's decisions on committed corpora as the native port's regression set (ADR-032 L4b, #1588).
// For each battle of each corpus (random-play, unavailable, search-fidelity) the actor plays one seat (alternating) against
// `random-legal`, `pending-first` or itself. Every decision is recorded as the scorer was given it and as the probe answered it
// (`damage-aware-trace.ts`), with the choice and the actor's counts after it. The Rust port replays the record
// (the native loop crate's `damage_aware_regression` test) and must reproduce every choice and every count. A regression set
// only: it is drawn from committed corpora, so it is not admission evidence (ADR-030 rule 7).
import { join } from "node:path";
import type { PublicMon } from "@areneon/public-state";
import { damageAwareActor } from "./damage-aware-actor.ts";
import { AssumedSetError, buildAssumedSet } from "./damage-aware-assumed-set.ts";
import type { DamageAwareConfig } from "./damage-aware-config.ts";
import type { TraceDecision, TraceReply } from "./damage-aware-trace.ts";
import type { Engine } from "./engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "./golden.ts";
import type { MechanicsConfig } from "./mechanics-config.ts";
import { MechanicsProbeError } from "./mechanics-error.ts";
import { type ProbeOutcome, probeMechanics } from "./mechanics-probe.ts";
import { loadRandomCorpus, pendingFirstActor, RANDOM_DIR, UNAVAILABLE_DIR } from "./random-corpus.ts";
import { randomLegalActor } from "./random-legal.ts";
import type { RulesSnapshot } from "./rules.ts";
import { type Actor, type ActorContext, declareReadsLegal, type Player, runBattle } from "./runner.ts";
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
  /** Set on the branch record only: which fault was injected into the actor's seams (`recordBranches`). */
  variant?: string;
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

/** The faults `recordBranches` injects: each one reaches a branch the corpora's honest games never do. */
export const BRANCH_VARIANTS = ["mirror", "refuse-damage", "refuse-stats", "assume-fails", "flag-lines", "tie-groups"] as const;
export type BranchVariant = (typeof BRANCH_VARIANTS)[number];

type Probe = (context: Parameters<typeof probeMechanics>[0], query: Parameters<typeof probeMechanics>[1]) => ProbeOutcome;

/** A probe that refuses (the engine's `MechanicsProbeError` for a declared state it does not take) the queries `refuse` names. */
function refusing(refuse: (kind: string, move: string | null, ordinal: number) => boolean): Probe {
  let stats = 0;
  return (context, query) => {
    const body = query.query;
    if (body.kind === "stats") stats += 1;
    if (refuse(body.kind, body.kind === "damage" ? body.move : null, stats)) throw new MechanicsProbeError("a declared state the engine does not take");
    return probeMechanics(context, query);
  };
}

/** A probe that answers every speed order with one tie group of all its actions (the honest probe meets equal speeds only on a pair of identical spreads, which the assumed sets never give). */
function tying(): Probe {
  return (context, query) => {
    const outcome = probeMechanics(context, query);
    const result = outcome.result as { kind: string; answer?: { kind: string; groups: number[][] } };
    if (result.kind !== "computed" || result.answer?.kind !== "speed_order") return outcome;
    return { ...outcome, result: { ...result, answer: { ...result.answer, groups: [result.answer.groups.flat()] } } as unknown as ProbeOutcome["result"] };
  };
}

/** An actor that sees one more line the reader cannot take before every `every`-th request (and keeps it there for the rest of the game): the reader flags it. */
function flagging(inner: Actor, every: number): Actor {
  const at: number[] = [];
  let calls = 0;
  return declareReadsLegal(((request, context) => {
    calls += 1;
    if (context === undefined) return inner(request, context);
    const last = context.channel.length - 1;
    if (calls % every === 0) at.push(last);
    const channel: string[] = [];
    context.channel.forEach((line, index) => {
      if (at.includes(index)) channel.push("|areneon-unknown-line|x");
      channel.push(line);
    });
    return inner(request, { ...context, channel } as ActorContext);
  }) as Actor, true);
}

/**
 * Record decisions that reach what the honest corpora never do (ADR-032 L4b-2, #1588): a probe refusal (a damage query, a `stats`
 * query), a request whose assumed set cannot be built, a reader that flagged a line, and a speed-order tie group, a mirror match.
 * The faults enter through the actor's own seams (`probe`, `assume`) or the channel it is given; the actor and its trace are as in `recordRegression`.
 */
export async function recordBranches(options: RegressionOptions): Promise<RegressionRecord> {
  const { engine, vocabulary, config, mechanics, snapshot } = options;
  const battles = loadRandomCorpus(RANDOM_DIR).slice(0, options.perCorpus);
  const games: RegressionGame[] = [];
  let total = 0;
  for (const variant of BRANCH_VARIANTS) {
    for (const [ordinal, battle] of battles.entries()) {
      const seat: Player = ordinal % 2 === 0 ? "p1" : "p2";
      const other: Player = seat === "p1" ? "p2" : "p1";
      const decisions: TraceDecision[] = [];
      let assumed = 0;
      const probe: Probe | undefined =
        variant === "refuse-damage"
          ? refusing((kind, move) => kind === "damage" && move !== null && move.length % 2 === 0)
          : variant === "refuse-stats"
            ? refusing((kind, _move, count) => kind === "stats" && count % 3 === 0)
            : variant === "tie-groups"
              ? tying()
              : undefined;
      const assume =
        variant === "assume-fails"
          ? (mon: PublicMon) => {
              assumed += 1;
              if (assumed % 4 === 3) throw new AssumedSetError("a fault injected by the regression recorder");
              return buildAssumedSet({ engine, vocabulary, config }, mon);
            }
          : undefined;
      const traced = damageAwareActor({
        engine, vocabulary, config, mechanics, snapshot, data_class: "synthetic",
        trace: { decision: (record) => void decisions.push(record) },
        ...(probe === undefined ? {} : { probe }),
        ...(assume === undefined ? {} : { assume }),
      });
      const actor: Actor = variant === "flag-lines" ? flagging(traced, 3) : traced;
      // a mirror match: both sides bring the seat's team, so equal speeds meet in the speed-order queries
      const teams = variant === "mirror" ? { p1: battle.teams[seat], p2: battle.teams[seat] } : battle.teams;
      const foe: Actor = variant === "mirror" ? damageAwareActor({ engine, vocabulary, config, mechanics, snapshot, data_class: "synthetic" }) : randomLegalActor(battle.actor_seeds[other]);
      await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: battle.seed, teams, actors: { [seat]: actor, [other]: foe } as Record<Player, Actor>, maxTurns: options.maxTurns, snapshot });
      for (const decision of decisions) decision.asks = decision.asks.map((ask) => ({ ...ask, reply: slim(ask.reply) }));
      games.push({ variant, corpus: "random", battle: battle.id, seat, opponent: "random-legal", decisions, counts: traced.report().counts });
      total += decisions.length;
    }
  }
  return { schema_version: 1, kind: "damage-aware-regression", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: options.maxTurns, decisions: total, games };
}
