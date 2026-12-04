// Record whole games of the TS `damage-aware@v3` actor for the native port's equality test (ADR-032 L4b-2b, #1588).
//
// The regression record (`damage-aware-regression.ts`) holds the scorer's inputs. This one holds what the real native reader and the
// real assumed-set machine need to rebuild those inputs themselves: each game's own team, the seat's whole channel, the decisions
// (the line each request was the last of, the legal set, the TS choice and counts), the legality outcome of every set the actor's
// assumed-set building and its own-Pokemon building asked the validator about, and every probe answer the actor met, keyed by the
// canonical JSON of the query. The Rust side feeds the channel to its reader, builds the view and the assumed sets natively, answers
// the probe from the table and must give the TS choice and the TS counts at every decision. A regression set, not admission evidence
// (ADR-030 rule 7).
import { damageAwareActor } from "./damage-aware-actor.ts";
import type { DamageAwareConfig } from "./damage-aware-config.ts";
import { jcs, type Json } from "./canonical-json.ts";
import type { Engine, PokemonSet } from "./engine.ts";
import { firstLegal, GOLDEN_FORMAT } from "./golden.ts";
import { legalityKey, legalityOutcome } from "./legality-service.ts";
import type { MechanicsConfig } from "./mechanics-config.ts";
import { MechanicsProbeError } from "./mechanics-error.ts";
import { failureReply, type Reply, slimReply } from "./probe-service.ts";
import { probeMechanics } from "./mechanics-probe.ts";
import type { RulesSnapshot } from "./rules.ts";
import type { TeamVocabulary } from "./team-vocabulary.ts";
import { pendingFirstActor } from "./random-corpus.ts";
import { randomLegalActor } from "./random-legal.ts";
import { type Actor, type ActorContext, declareReadsLegal, type Player, runBattle } from "./runner.ts";

export type { Reply };

export interface GameDecision {
  request_seq: number;
  phase: string;
  /** The number of channel lines up to and including this request. */
  channel_len: number;
  choices: string[];
  pending: string[];
  choice: string;
  /** The probe queries this decision ran (memo hits are not asked), in order: the native seat must ask exactly these. */
  probe_keys: string[];
  counts: Record<string, number>;
}

export interface RecordedGame {
  corpus: string;
  battle: string;
  /** Games of one invariance pair share it: the same battle seed and teams but for the opponent's unrevealed fields. */
  pair: string | null;
  seat: Player;
  opponent: string;
  team: PokemonSet[];
  /** An invariance pair's other seat's team: the negative control's hidden input, never an input of the actor. */
  opponent_team: PokemonSet[] | null;
  channel: string[];
  decisions: GameDecision[];
  counts: Record<string, number>;
}

export interface GamesRecord {
  schema_version: 1;
  kind: "damage-aware-games";
  data_class: "synthetic";
  policy_id: string;
  format_id: string;
  engine_commit: string;
  max_turns: number;
  games: RecordedGame[];
  /** Legality outcomes by `legalityKey` (the legality cache's key). */
  legality: Record<string, unknown>;
  /** Probe answers by the JCS of the query (`MechanicsQuery.query`). */
  probe: Record<string, Reply>;
}

export interface GamesOptions {
  perCorpus: number;
  pairs: number;
  maxTurns: number;
}

type ValidatorLike = { validateSet(set: PokemonSet, options: unknown): string[] | null };

/** The engine with every `validateSet` call of the actor's own building recorded (the probe gets the real engine, see below). */
export function recording(real: Engine, seen: Map<string, PokemonSet>): Engine {
  const validator = (format: string): unknown => {
    const inner = real.sim.TeamValidator.get(format) as unknown as ValidatorLike;
    return new Proxy(inner, {
      get(target, property) {
        if (property === "validateSet") {
          return (set: PokemonSet, options: unknown) => {
            seen.set(legalityKey(format, real.commit, set), structuredClone(set));
            return target.validateSet(set, options);
          };
        }
        const value = Reflect.get(target, property) as unknown;
        return typeof value === "function" ? (value as (...args: unknown[]) => unknown).bind(target) : value;
      },
    });
  };
  const sim = new Proxy(real.sim, {
    get(target, property) {
      if (property === "TeamValidator") return new Proxy(target.TeamValidator, { get: (t, p) => (p === "get" ? validator : Reflect.get(t, p)) });
      return Reflect.get(target, property) as unknown;
    },
  });
  return new Proxy(real, { get: (target, property) => (property === "sim" ? sim : (Reflect.get(target, property) as unknown)) });
}

/** What recording a game needs: the pinned engine, the committed records and the vocabulary the actor reads. */
export interface RecorderContext {
  engine: Engine;
  vocabulary: TeamVocabulary;
  snapshot: RulesSnapshot;
  config: DamageAwareConfig;
  mechanics: MechanicsConfig;
}

export interface RecordedInto {
  legality: Map<string, PokemonSet>;
  probe: Map<string, Reply>;
  own: Map<string, PokemonSet>;
}

export const newRecordedInto = (): RecordedInto => ({ legality: new Map(), probe: new Map(), own: new Map() });

/** One battle to record: the seat the actor plays, who plays the other, the seed, the teams and the other seat's stream seeds. */
export interface GameSpec {
  corpus: string;
  battle: string;
  pair: string | null;
  seat: Player;
  opponent: string;
  seed: string;
  teams: Record<Player, PokemonSet[]>;
  actor_seeds: Record<Player, number>;
}

/** Play `spec` with the traced actor on its seat and record it into `into`. */
export async function playRecorded(ctx: RecorderContext, into: RecordedInto, spec: GameSpec, maxTurns: number): Promise<RecordedGame> {
  const seen = new Map<string, PokemonSet>();
  const asked = recording(ctx.engine, seen);
  const probe = (context: Parameters<typeof probeMechanics>[0], query: Parameters<typeof probeMechanics>[1]): ReturnType<typeof probeMechanics> => {
    const key = jcs(query.query as unknown as Json);
    ran.push(key);
    try {
      const outcome = probeMechanics({ ...context, engine: ctx.engine }, query);
      into.probe.set(key, slimReply(outcome.result as never));
      return outcome;
    } catch (error) {
      // a defect is thrown on (the run aborts); a probe's refusal is the answer the actor meets, recorded as such
      into.probe.set(key, failureReply(query.query, error as MechanicsProbeError));
      throw error;
    }
  };
  const ran: string[] = [];
  const inner = damageAwareActor({ engine: asked, vocabulary: ctx.vocabulary, config: ctx.config, mechanics: ctx.mechanics, snapshot: ctx.snapshot, data_class: "synthetic", probe });
  const decisions: GameDecision[] = [];
  let last: ActorContext | undefined;
  let team: PokemonSet[] = [];
  const traced: Actor = declareReadsLegal(((request, context) => {
    const choice = inner(request, context) as string; // the damage-aware actor answers synchronously
    const at = context as ActorContext;
    const legal = request.legal as NonNullable<typeof request.legal>; // `declareReadsLegal`: every request carries its legal set
    last = at;
    team = structuredClone(at.team as PokemonSet[]);
    decisions.push({ request_seq: request.request_seq, phase: request.phase, channel_len: at.channel.length, choices: request.phase === "preview" ? legal.choices.slice(0, 1) : [...legal.choices], pending: [...legal.pending], choice, probe_keys: ran.splice(0), counts: { ...inner.report().counts } });
    // the own actives the actor reads (`ownSlot`): the team's set with the request's item, found by the shown name; the cache will be asked its paste
    const body = request.request as { side: { pokemon: { ident: string; item: string }[] }; active?: unknown[] };
    const dex = ctx.engine.sim.Dex.mod(ctx.engine.sim.Dex.formats.get(GOLDEN_FORMAT).mod) as unknown as { items: { get(id: string): { name: string } }; species: { get(name: string): { baseSpecies: string } } };
    body.side.pokemon.slice(0, (body.active ?? []).length).forEach((entry) => {
      const name = entry.ident.slice(entry.ident.indexOf(": ") + 2);
      const item = entry.item;
      for (const set of team.filter((candidate) => [candidate.name, candidate.name === "" ? candidate.species : "", dex.species.get(candidate.species).baseSpecies].includes(name))) {
        const own: PokemonSet = { ...structuredClone(set), item: dex.items.get(item).name };
        into.own.set(legalityKey(GOLDEN_FORMAT, ctx.engine.commit, own), own);
      }
    });
    return choice;
  }) as Actor, true);
  const other: Player = spec.seat === "p1" ? "p2" : "p1";
  const foe: Actor = spec.opponent === "random-legal" ? randomLegalActor(spec.actor_seeds[other]) : spec.opponent === "pending-first" ? pendingFirstActor(spec.actor_seeds[other]) : firstLegal;
  await runBattle({ engine: ctx.engine, formatId: GOLDEN_FORMAT, seed: spec.seed, teams: spec.teams, actors: { [spec.seat]: traced, [other]: foe } as Record<Player, Actor>, maxTurns, snapshot: ctx.snapshot });
  for (const [key, set] of seen) into.legality.set(key, set);
  return { corpus: spec.corpus, battle: spec.battle, pair: spec.pair, seat: spec.seat, opponent: spec.opponent, team, opponent_team: spec.pair === null ? null : structuredClone(spec.teams[other]), channel: [...(last as ActorContext).channel], decisions, counts: { ...inner.report().counts } };
}


const byKey = <T>(map: Map<string, T>): Record<string, T> => Object.fromEntries([...map].sort(([a], [b]) => (a < b ? -1 : 1)));

/** The legality outcomes the recorded games need (the actor's assumed-set sets and the own-Pokemon sets the view will ask the cache about) and the probe answers, sorted by key. */
export function recordedTables(ctx: RecorderContext, into: RecordedInto): { legality: Record<string, unknown>; probe: Record<string, Reply> } {
  const legality = new Map<string, unknown>();
  for (const [key, set] of [...into.legality, ...into.own]) legality.set(key, legalityOutcome(ctx.engine, GOLDEN_FORMAT, set));
  return { legality: byKey(legality), probe: byKey(into.probe) };
}
