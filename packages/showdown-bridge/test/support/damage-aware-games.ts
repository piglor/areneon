// Record whole games of the TS `damage-aware@v3` actor for the native port's equality test (ADR-032 L4b-2b, #1588).
//
// The regression record (`damage-aware-regression.ts`) holds the scorer's inputs. This one holds what the real native reader and the
// real assumed-set machine need to rebuild those inputs themselves: each game's own team, the seat's whole channel, the decisions
// (the line each request was the last of, the legal set, the TS choice and counts), the legality outcome of every set the actor's
// assumed-set building and its own-Pokemon building asked the validator about, and every probe answer the actor met, keyed by the
// canonical JSON of the query. The Rust side feeds the channel to its reader, builds the view and the assumed sets natively, answers
// the probe from the table and must give the TS choice and the TS counts at every decision. A regression set, not admission evidence
// (ADR-030 rule 7).
import { join } from "node:path";
import { damageAwareActor } from "../../src/damage-aware-actor.ts";
import { loadDamageAwareConfig } from "../../src/damage-aware-config.ts";
import { jcs, type Json } from "../../src/canonical-json.ts";
import type { Engine, PokemonSet } from "../../src/engine.ts";
import { firstLegal, GOLDEN_DIR, GOLDEN_FORMAT } from "../../src/golden.ts";
import { legalityKey, legalityOutcome } from "../../src/legality-service.ts";
import { loadMechanicsConfig } from "../../src/mechanics-config.ts";
import { MechanicsProbeError } from "../../src/mechanics-error.ts";
import { probeMechanics } from "../../src/mechanics-probe.ts";
import { loadRandomCorpus, pendingFirstActor, RANDOM_DIR, UNAVAILABLE_DIR } from "../../src/random-corpus.ts";
import { randomLegalActor } from "../../src/random-legal.ts";
import { type Actor, type ActorContext, declareReadsLegal, type Player, runBattle } from "../../src/runner.ts";
import { engine, snapshot, vocabulary } from "../damage-aware-support.ts";
import { mutated, withGenders } from "../damage-aware-invariance-support.ts";

/** The words of the probe's two speed-order limits and of its declared-status refusal (`damage-aware-view.ts`). */
const UNQUEUEABLE = "the action needs more than a move and a Mega Evolution";
const FRACTIONAL = "the action's priority is not a whole number";
const STATUS_REFUSED = "the engine does not take that status";

/** A probe's answer as the native side reads it (`wire.rs`): the outcome of a query, or the refusal or limit it raised. */
export type Reply = { kind: "computed"; answer: unknown } | { kind: "unsupported" } | { kind: "limit" } | { kind: "refused"; status: boolean };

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
function recording(real: Engine, seen: Map<string, PokemonSet>): Engine {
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

function slimReply(result: { kind: string; answer?: { kind: string } & Record<string, unknown> }): Reply {
  if (result.kind === "unsupported") return { kind: "unsupported" };
  const answer = result.answer as Record<string, unknown>;
  if (answer.kind === "stats") return { kind: "computed", answer: { kind: "stats", stats: { hp: (answer.stats as { hp: number }).hp } } };
  if (answer.kind === "damage") return { kind: "computed", answer: { kind: "damage", no_crit: answer.no_crit, crit: answer.crit, crit_chance: answer.crit_chance, hp_current: answer.hp_current } };
  if (answer.kind === "speed_order") return { kind: "computed", answer: { kind: "speed_order", groups: answer.groups } };
  throw new Error(`a probe answer of a kind the record does not keep: ${String(answer.kind)}`);
}

interface Setup {
  config: ReturnType<typeof loadDamageAwareConfig>;
  mechanics: ReturnType<typeof loadMechanicsConfig>;
}

/** Play `battle` with the traced actor on `seat` and record it into `into`. */
async function playOne(setup: Setup, into: { legality: Map<string, PokemonSet>; probe: Map<string, Reply>; own: Map<string, PokemonSet> }, spec: { corpus: string; battle: string; pair: string | null; seat: Player; opponent: string; seed: string; teams: Record<Player, PokemonSet[]>; actor_seeds: Record<Player, number> }, maxTurns: number): Promise<RecordedGame> {
  const seen = new Map<string, PokemonSet>();
  const asked = recording(engine, seen);
  const probe = (context: Parameters<typeof probeMechanics>[0], query: Parameters<typeof probeMechanics>[1]): ReturnType<typeof probeMechanics> => {
    const key = jcs(query.query as unknown as Json);
    ran.push(key);
    try {
      const outcome = probeMechanics({ ...context, engine }, query);
      into.probe.set(key, slimReply(outcome.result as never));
      return outcome;
    } catch (error) {
      if (!(error instanceof MechanicsProbeError)) throw error;
      const limit = query.query.kind === "speed_order" && (error.message.startsWith(UNQUEUEABLE) || error.message.startsWith(FRACTIONAL));
      into.probe.set(key, limit ? { kind: "limit" } : { kind: "refused", status: error.message.startsWith(STATUS_REFUSED) });
      throw error;
    }
  };
  const ran: string[] = [];
  const inner = damageAwareActor({ engine: asked, vocabulary, config: setup.config, mechanics: setup.mechanics, snapshot, data_class: "synthetic", probe });
  const decisions: GameDecision[] = [];
  let last: ActorContext | undefined;
  let team: PokemonSet[] = [];
  const traced: Actor = declareReadsLegal(((request, context) => {
    const choice = inner(request, context) as string; // the damage-aware actor answers synchronously
    const at = context as ActorContext;
    last = at;
    team = structuredClone(at.team as PokemonSet[]);
    decisions.push({ request_seq: request.request_seq, phase: request.phase, channel_len: at.channel.length, choices: request.phase === "preview" ? (request.legal?.choices ?? []).slice(0, 1) : [...(request.legal?.choices ?? [])], pending: [...(request.legal?.pending ?? [])], choice, probe_keys: ran.splice(0), counts: { ...inner.report().counts } });
    // the own actives the actor reads (`ownSlot`): the team's set with the request's item, found by the shown name; the cache will be asked its paste
    const body = request.request as { side?: { pokemon?: { ident?: string; item?: string }[] }; active?: unknown[] };
    const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GOLDEN_FORMAT).mod) as unknown as { items: { get(id: string): { name: string } }; species: { get(name: string): { baseSpecies: string } } };
    (body.side?.pokemon ?? []).slice(0, body.active?.length ?? 0).forEach((entry) => {
      const ident = entry.ident ?? "";
      const name = ident.slice(ident.indexOf(": ") + 2);
      const item = entry.item ?? "";
      for (const set of team.filter((candidate) => [candidate.name, candidate.name === "" ? candidate.species : "", dex.species.get(candidate.species).baseSpecies].includes(name))) {
        const own: PokemonSet = { ...structuredClone(set), item: item === "" ? "" : dex.items.get(item).name };
        into.own.set(legalityKey(GOLDEN_FORMAT, engine.commit, own), own);
      }
    });
    return choice;
  }) as Actor, true);
  const other: Player = spec.seat === "p1" ? "p2" : "p1";
  const foe: Actor = spec.opponent === "random-legal" ? randomLegalActor(spec.actor_seeds[other]) : spec.opponent === "pending-first" ? pendingFirstActor(spec.actor_seeds[other]) : firstLegal;
  await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: spec.seed, teams: spec.teams, actors: { [spec.seat]: traced, [other]: foe } as Record<Player, Actor>, maxTurns, snapshot });
  for (const [key, set] of seen) into.legality.set(key, set);
  return { corpus: spec.corpus, battle: spec.battle, pair: spec.pair, seat: spec.seat, opponent: spec.opponent, team, opponent_team: spec.pair === null ? null : structuredClone(spec.teams[other]), channel: [...(last?.channel ?? [])], decisions, counts: { ...inner.report().counts } };
}

/** Record the games: the corpora's front battles (the seat alternates, three kinds of opponent) and invariance pairs. */
export async function recordGames(options: GamesOptions): Promise<GamesRecord> {
  const config = loadDamageAwareConfig("v3", vocabulary);
  const mechanics = loadMechanicsConfig(GOLDEN_FORMAT);
  const setup: Setup = { config, mechanics };
  const into = { legality: new Map<string, PokemonSet>(), probe: new Map<string, Reply>(), own: new Map<string, PokemonSet>() };
  const corpora = [
    { name: "random", battles: loadRandomCorpus(RANDOM_DIR) },
    { name: "unavailable", battles: loadRandomCorpus(UNAVAILABLE_DIR) },
    { name: "search-fidelity", battles: loadRandomCorpus(join(GOLDEN_DIR, "search-fidelity")) },
  ];
  const opponents = ["random-legal", "pending-first"] as const;
  const games: RecordedGame[] = [];
  let ordinal = 0;
  for (const corpus of corpora) {
    for (const battle of corpus.battles.slice(0, options.perCorpus)) {
      const seat: Player = ordinal % 2 === 0 ? "p1" : "p2";
      games.push(await playOne(setup, into, { corpus: corpus.name, battle: battle.id, pair: null, seat, opponent: opponents[ordinal % opponents.length] as string, seed: battle.seed, teams: battle.teams, actor_seeds: battle.actor_seeds }, options.maxTurns));
      ordinal += 1;
    }
  }
  // invariance pairs: the actor on p1 against a first-legal opponent whose team differs in nature, Stat Points, items and moves 2 to 4
  for (const battle of loadRandomCorpus(RANDOM_DIR).slice(0, options.pairs)) {
    const base = { p1: withGenders(battle.teams.p1), p2: withGenders(battle.teams.p2) };
    const twin = { p1: base.p1, p2: withGenders(mutated(base.p2)) };
    for (const [index, teams] of [base, twin].entries()) {
      games.push(await playOne(setup, into, { corpus: "invariance", battle: battle.id, pair: battle.id, seat: "p1", opponent: "first-legal", seed: battle.seed, teams, actor_seeds: battle.actor_seeds }, options.maxTurns));
      void index;
    }
  }
  // the legality outcomes: the actor's assumed-set sets and the own-Pokemon sets the view will ask the cache about
  const legality: Record<string, unknown> = {};
  for (const [key, set] of [...into.legality, ...into.own]) legality[key] = legalityOutcome(engine, GOLDEN_FORMAT, set);
  const sorted = <T>(map: Map<string, T>): Record<string, T> => Object.fromEntries([...map].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
  return { schema_version: 1, kind: "damage-aware-games", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: options.maxTurns, games, legality: Object.fromEntries(Object.entries(legality).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))), probe: sorted(into.probe) };
}
