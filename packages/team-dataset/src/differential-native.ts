// The native probe through the differential harness (ADR-030 level 1, #1534): the composition root that joins the engine-free core
// (`@areneon/differential`), the pinned probe as the oracle and the native probe backend (`nativeProbeBackend`: the declared-state
// layer of the vendored Ninjask fork), at the mechanics-query level. The backend answers `damage`, `speed_order` and `stats` queries;
// what it abstains on (a history block, a move whose pre-hit steps it does not model, a state the engine refuses) routes to the pinned
// probe and is no evidence either way, so only ANSWERED queries are compared and tallied (the harness would read an abstention as a
// difference); coverage is counted beside the tally. Evaluation code never imports this module (a source scan in its test).
//
// Corpora (the same rules as the damage kernel's, `differential-kernel.ts`):
// - regression: the committed random, search-fidelity and unavailable corpora, queried as the `probe-damage/2` builder issues them;
//   the move sweep (every damaging move of the roster through eleven states) and the speed sweep (seeded random `speed_order`
//   queries over every speed-relevant ability, item, status, field and Mega state); the damage kernel's interaction sweep and its
//   targeted corpus. Debugging evidence, never admission.
// - fresh: seeded random-legal battles on the generator pool, drawn from the native backend version's fresh seed (ADR-030 rule 7).
import {
  addBatch,
  type Backend,
  buildLedger,
  type BackendAdmission,
  compareBatch,
  type CorpusSpec,
  type CorpusTally,
  freshCorpusId,
  freshSeed,
  type Level,
  MIN_FRESH_ITEMS,
  newTally,
  type Refusal,
  sha256Jcs,
} from "@areneon/differential";
import {
  ACTIVE_OPEN_FORMAT,
  type TeamSheets,
  buildFeaturesG,
  createFeatureMemo,
  decodeRequest,
  driveSync,
  type Engine,
  enumerateCandidates,
  withRecordedSwitches,
  exportPaste,
  importPaste,
  FeatureBuildError,
  type GenerationTeamPool,
  goldenTeamVocabulary,
  batchRunnerOf,
  mechanicsQueryHash,
  type MechanicsResult,
  nativeAbstained,
  nativeBatchRunnerOf,
  type NativeRowCounts,
  type NativeProbeBackend,
  type NativeProbeCommand,
  nativeProbeBackend,
  observationOf,
  type ParsedMechanicsQuery,
  type PokemonSet,
  type Player,
  playerChannel,
  type ProbeBackend,
  probeBackend,
  RANDOM_MAX_TURNS,
  type RandomBattleFile,
  readMechanicsQuery,
  type Settled,
} from "@areneon/showdown-bridge";
import { DIFFERENTIAL_FEATURE_SETS, type HarnessConfigs, harnessConfigs, mechanicsHarnessLevel, remembering, COMMITTED_CORPORA, corpusBattles, corpusHash } from "./differential-mechanics.ts";
import { playSweepBattle } from "./reducer-sweep.ts";

/** The backend kind the ledger names. */
export const NATIVE_KIND = "native-probe";

/** The feature set whose queries the native backend is asked: `probe-damage/2` (it holds `/1`'s by the same code). */
export const NATIVE_FEATURE_SET = "probe-damage/2" as const;

/** The set whose opposing sets come from the opponent's sheet; a campaign asks it in open-sheet games. */
export const SHEET_FEATURE_SET = "probe-damage-sheet/1" as const;

/** The feature sets a fresh corpus can hold the queries of: the self-differential's, and the two that read the state on the field. */
export const CAMPAIGN_FEATURE_SETS = [...DIFFERENTIAL_FEATURE_SETS, "probe-damage/4", SHEET_FEATURE_SET] as const;
export type CampaignFeatureSet = (typeof CAMPAIGN_FEATURE_SETS)[number];

/** A set's configs: the two that read the state on the field ask under `probe-damage/2`'s (the same damage configs, no outcome config). */
const configsOf = (h: Pick<NativeHarness, "configs">, set: CampaignFeatureSet) => h.configs.sets[set === "probe-damage/4" || set === SHEET_FEATURE_SET ? NATIVE_FEATURE_SET : set];

/** What one corpus through the native backend gave: the tally of the answered queries and the coverage counts. */
export interface NativeCorpusRun {
  tally: CorpusTally;
  /** Distinct queries the builders (or the sweep) issued, by kind, and how many the native backend answered (by kind). */
  queries: Record<string, number>;
  answered: Record<string, number>;
  /** Abstentions by entity (`<kind>:<id>`). */
  abstained: Map<string, number>;
  battles: number;
  /** Items whose bytes were equal but whose `queue_read` note differed, by query kind (each also a difference of the tally). */
  note_differences: Record<string, number>;
}

export interface NativeHarness {
  engine: Engine;
  configs: HarnessConfigs;
  native: NativeProbeBackend;
  level: Level<ParsedMechanicsQuery, MechanicsResult>;
}

export function nativeHarness(engine: Engine, backendCommit: string, command: NativeProbeCommand): NativeHarness {
  const configs = harnessConfigs(engine);
  return { engine, configs, native: nativeProbeBackend(engine, { config: configs.oracle, snapshot: configs.snapshot, command, backend_commit: backendCommit }), level: mechanicsHarnessLevel(engine) };
}

const BATCH = 256;
const bump = (table: Record<string, number>, key: string): void => void (table[key] = (table[key] ?? 0) + 1);

interface Accumulator {
  run: NativeCorpusRun;
  seen: Set<string>;
}

const accumulator = (spec: CorpusSpec): Accumulator => ({ run: { tally: newTally(spec), queries: {}, answered: {}, abstained: new Map(), battles: 0, note_differences: {} }, seen: new Set() });

/** The `queue_read` note an answer carries (the pinned probe's `observationOf`, the native probe's wire note), or null when it has none. */
const noteOf = (result: object): boolean | null => observationOf(result)?.queue_read ?? null;

/**
 * `compareBatch`, and for each `move_outcome` item whose bytes are equal also the `queue_read` note: the fold of `probe-outcome/1` reads
 * the native note, so a note that differs from the pinned probe's is a difference exactly like a byte difference (field `$note.queue_read`;
 * it revokes the item's entities), counted by kind in `notes`. No note on both sides is equal; a note on one side only is a difference.
 */
export function compareNoted(level: Level<ParsedMechanicsQuery, MechanicsResult>, oracle: Backend<ParsedMechanicsQuery, MechanicsResult>, backend: Backend<ParsedMechanicsQuery, MechanicsResult>, inputs: readonly ParsedMechanicsQuery[], first: number, notes: Record<string, number>): ReturnType<typeof compareBatch> {
  let expected: Settled[] = [];
  let got: Settled[] = [];
  const cmp = compareBatch(level, { ...oracle, run: (batch) => (expected = oracle.run(batch) as never) }, { ...backend, run: (batch) => (got = backend.run(batch) as never) }, inputs, first);
  inputs.forEach((q, i) => {
    const item = cmp.items[i];
    const a = expected[i];
    const b = got[i];
    if (q.query.kind !== "move_outcome" || item === undefined || item.difference !== null || !a?.ok || !b?.ok) return;
    if (noteOf(a.result) === noteOf(b.result)) return;
    item.difference = { position: item.position, reason: "value", field: "$note.queue_read", entities: item.entities };
    bump(notes, q.query.kind);
  });
  return cmp;
}

/**
 * Add queries: each distinct query once; the native backend's abstentions counted (by entity) and left out; the answered ones
 * compared with the oracle in batches.
 */
function addQueries(h: NativeHarness, acc: Accumulator, queries: readonly ParsedMechanicsQuery[], oracle: ProbeBackend): void {
  const answered: ParsedMechanicsQuery[] = [];
  for (let first = 0; first < queries.length; first += BATCH) {
    const slice: ParsedMechanicsQuery[] = [];
    for (const q of queries.slice(first, first + BATCH)) {
      const key = mechanicsQueryHash(q);
      if (acc.seen.has(key)) continue;
      acc.seen.add(key);
      bump(acc.run.queries, q.query.kind);
      slice.push(q);
    }
    h.native.run(slice).forEach((settled, i) => {
      const q = slice[i] as ParsedMechanicsQuery;
      if (nativeAbstained(settled)) {
        const entity = (settled as { error: { entity: string } }).error.entity;
        acc.run.abstained.set(entity, (acc.run.abstained.get(entity) ?? 0) + 1);
      } else {
        bump(acc.run.answered, q.query.kind);
        answered.push(q);
      }
    });
  }
  for (let first = 0; first < answered.length; first += BATCH) {
    addBatch(acc.run.tally, compareNoted(h.level, oracle as Backend<ParsedMechanicsQuery, MechanicsResult>, h.native as Backend<ParsedMechanicsQuery, MechanicsResult>, answered.slice(first, first + BATCH), acc.run.tally.items, acc.run.note_differences));
  }
}

/** A build the builder itself refuses (`reader_flagged`, `assumed_set`) is no query; any other error is a defect. */
export function refusedBuild(error: unknown): void {
  if (!(error instanceof FeatureBuildError)) throw error;
}

type Lists = ReadonlyMap<number, { choice: string; pending: boolean }[]>;

/** The list an actor was given at each request it answered, by the request's line: `lines` is its channel, `n` the channel's length when it was asked. */
export const givenLists = (lines: readonly string[], decisions: readonly { n: number; candidates: { choice: string; pending: boolean }[] }[]): Lists =>
  new Map(decisions.map(({ n, candidates }) => [lines.slice(0, n).findLastIndex((line) => line.startsWith("|request|")), candidates]));

/**
 * A battle of a fresh corpus, with the lists its actors were given: a finished recording alone does not always say which own switch waited
 * at a forced switch (its Pokemon may be dragged out in the same turn). `failure`: the battle did not finish and has no queries.
 */
export interface FreshBattle extends RandomBattleFile {
  lists: Record<Player, Lists>;
  failure?: string;
}

/** The queries (each once per game and seat's memo; `nativeQueries` and the accumulator keep each once) the `probe-damage/2` builder issues at every request of both seats of `battles`, the oracle answering each as it is asked (one memo per game, as in play). */
export function builderQueries(h: NativeHarness, battles: readonly (RandomBattleFile & Partial<Pick<FreshBattle, "lists">>)[], oracle: ProbeBackend, featureSet: CampaignFeatureSet = NATIVE_FEATURE_SET, sheets: TeamSheets = "closed"): ParsedMechanicsQuery[] {
  const queries: ParsedMechanicsQuery[] = [];
  const ask = (query: ParsedMechanicsQuery): MechanicsResult => {
    queries.push(query);
    const settled = oracle.run([query])[0] as Settled;
    if (!settled.ok) throw settled.error;
    return settled.result;
  };
  for (const battle of battles) {
    for (const player of ["p1", "p2"] as Player[]) {
      const lines = battle.channels[player].lines;
      const team = battle.teams[player] as PokemonSet[];
      const memo = createFeatureMemo();
      lines.forEach((line, i) => {
        if (!line.startsWith("|request|")) return;
        const decoded = decodeRequest(line.slice("|request|".length));
        if (decoded.phase === "wait") return;
        const candidates = battle.lists?.[player].get(i) ?? enumerateCandidates(withRecordedSwitches(decoded, lines, i)).candidates.map(({ choice, pending }) => ({ choice, pending }));
        const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: lines.slice(0, i + 1) }, sheets);
        try {
          driveSync(buildFeaturesG(h.engine, configsOf(h, featureSet), channel, team, candidates, memo, featureSet), ask);
        } catch (error) {
          refusedBuild(error);
        }
      });
    }
  }
  return queries;
}

const defaultOracle = (h: NativeHarness) => () => remembering(probeBackend(h.engine, { config: h.configs.oracle, snapshot: h.configs.snapshot }));

/** One committed corpus as a regression corpus of the native backend (the first `limit` battles when given). */
export function nativeRegression(h: NativeHarness, corpus: { id: string; dir: string }, limit?: number, featureSet: CampaignFeatureSet = NATIVE_FEATURE_SET): NativeCorpusRun {
  const source = corpusHash(corpus.dir, limit);
  const acc = accumulator({ id: featureSet === NATIVE_FEATURE_SET ? corpus.id : `${corpus.id}-${featureSet.replace(/[^a-z0-9]+/g, "-")}`, kind: "regression", seed: source, pool: source });
  for (const battle of corpusBattles(corpus.dir, limit)) {
    const oracle = defaultOracle(h)();
    addQueries(h, acc, builderQueries(h, [battle], oracle, featureSet), oracle);
    acc.run.battles += 1;
  }
  return acc.run;
}

/** The rows of one feature set built twice at every decision of a corpus: by the pinned probe (the reference) and by the native rows path. */
export interface RowsEquality {
  decisions: number;
  /** Decisions the builder refused itself (`reader_flagged`, `assumed_set`), the same in both. */
  refused: number;
  /** The decisions whose rows or `feature_set_hash` differ between the two builds (ids: `<battle>:<player>:<line index>`). */
  differing: string[];
  /** For each differing decision, the first query the two builds answered differently (kind, then the two outcomes, truncated). */
  detail: string[];
  /** The digest of every decision's rows, reference first (JCS), so a run states what it compared. */
  rows_digest: string;
  native_digest: string;
  routed: NativeRowCounts;
  /** Wall-clock milliseconds the two builds took (measurements, not evidence). */
  ms: { reference: number; native: number };
}

/**
 * The rows of `featureSet` at EVERY decision of the first `limit` battles of `corpus`, built by the reference (the pinned probe)
 * and through the native rows path (native first, the pinned probe on an abstention): byte-equal, including `feature_set_hash`.
 */
export function rowsEquality(h: NativeHarness, corpus: { id: string; dir: string }, featureSet: (typeof DIFFERENTIAL_FEATURE_SETS)[number], limit?: number): RowsEquality {
  // The reference is the builder's own production path: the wave's batch of the pinned probe (`batchRunnerOf`).
  const pinnedBatch = batchRunnerOf(h.engine, h.configs.sets[featureSet]).batch;
  const { batch, counts } = nativeBatchRunnerOf(h.engine, h.configs.sets[featureSet], h.native);
  let trace: string[] = [];
  const show = (settled: Settled): string => JSON.stringify(settled.ok ? settled.result.kind === "computed" ? settled.result.answer : settled.result : String(settled.error)).slice(0, 400);
  const viaReference = (query: ParsedMechanicsQuery): MechanicsResult => {
    const settled = pinnedBatch([query])[0] as Settled;
    trace.push(`${query.query.kind} ${show(settled)}`);
    if (!settled.ok) throw settled.error;
    return settled.result;
  };
  let nativeTrace: string[] = [];
  const viaNative = (query: ParsedMechanicsQuery): MechanicsResult => {
    const settled = batch([query])[0] as Settled;
    nativeTrace.push(`${query.query.kind} ${show(settled)}`);
    if (!settled.ok) throw settled.error;
    return settled.result;
  };
  const out: RowsEquality = { decisions: 0, refused: 0, differing: [], detail: [], rows_digest: "", native_digest: "", routed: counts, ms: { reference: 0, native: 0 } };
  const refDigests: string[] = [];
  const natDigests: string[] = [];
  for (const battle of corpusBattles(corpus.dir, limit)) {
    for (const player of ["p1", "p2"] as Player[]) {
      const lines = battle.channels[player].lines;
      const team = battle.teams[player] as PokemonSet[];
      const refMemo = createFeatureMemo();
      const natMemo = createFeatureMemo();
      lines.forEach((line, i) => {
        if (!line.startsWith("|request|")) return;
        const decoded = decodeRequest(line.slice("|request|".length));
        if (decoded.phase === "wait") return;
        const candidates = enumerateCandidates(withRecordedSwitches(decoded, lines, i)).candidates.map(({ choice, pending }) => ({ choice, pending }));
        const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: lines.slice(0, i + 1) });
        const build = (memo: ReturnType<typeof createFeatureMemo>, run: (q: ParsedMechanicsQuery) => MechanicsResult): { digest: string; refused: boolean; ms: number } => {
          const t0 = performance.now();
          try {
            const features = driveSync(buildFeaturesG(h.engine, h.configs.sets[featureSet], channel, team, candidates, memo, featureSet), run);
            return { digest: sha256Jcs(features as unknown as Parameters<typeof sha256Jcs>[0]), refused: false, ms: performance.now() - t0 };
          } catch (error) {
            refusedBuild(error);
            return { digest: "refused", refused: true, ms: performance.now() - t0 };
          }
        };
        trace = [];
        nativeTrace = [];
        const a = build(refMemo, viaReference);
        const b = build(natMemo, viaNative);
        out.decisions += 1;
        out.ms.reference += a.ms;
        out.ms.native += b.ms;
        if (a.refused) out.refused += 1;
        // The queries the builder asked are part of the comparison: they must not depend on the route that answered (#1612).
        if (a.digest !== b.digest || trace.join("\n") !== nativeTrace.join("\n")) {
          out.differing.push(`${battle.id}:${player}:${i}`);
          // The first query whose answer differs, else the first query only one side asked (one trace is a prefix of
          // the other); none when both asked the same queries with the same answers and the digests still differ, which
          // is state carried from an earlier decision of the player (a memo hit embeds a value no query of this one shows).
          const first = trace.findIndex((t, k) => t !== nativeTrace[k]);
          const at = first >= 0 || trace.length === nativeTrace.length ? first : Math.min(trace.length, nativeTrace.length);
          out.detail.push(at >= 0 ? `${at}: ${trace[at] ?? "-"} ||| ${nativeTrace[at] ?? "-"}` : `no query differs (${trace.length} queries): state carried from an earlier decision`);
        }
        refDigests.push(a.digest);
        natDigests.push(b.digest);
      });
    }
  }
  out.rows_digest = sha256Jcs(refDigests);
  out.native_digest = sha256Jcs(natDigests);
  return out;
}

/** The pool a fresh corpus is drawn from, by its identity (the team hashes in pool order). */
export const poolHash = (pool: GenerationTeamPool): string => sha256Jcs({ hashes: [...pool.hashes], purpose: "native-probe-pool/1" });

/** The battle a fresh corpus plays at `index`: a function of the backend version's fresh seed and the pool alone. */
export async function freshBattle(h: NativeHarness, pool: GenerationTeamPool, index: number, maxTurns: number = RANDOM_MAX_TURNS, sheets: TeamSheets = "closed"): Promise<FreshBattle> {
  const battle = await playSweepBattle(h.engine, sheets === "open" ? ACTIVE_OPEN_FORMAT : h.configs.oracle.format_id, pool, { run_key: `fresh-${freshSeed(h.native)}`, mix: "random-legal", index, max_turns: maxTurns });
  const channel = (player: "p1" | "p2") => ({ schema_version: 1 as const, data_class: "synthetic" as const, player, lines: battle.channels[player] });
  const lists = (player: "p1" | "p2") => givenLists(battle.channels[player], battle.decisions[player]);
  return { schema_version: 1, data_class: "synthetic", provenance: "fresh", id: `f${index}`, seed: battle.seed, actor_seeds: { p1: 0, p2: 0 }, teams: battle.teams, winner: battle.winner, turns: battle.turns, channels: { p1: channel("p1"), p2: channel("p2") }, lists: { p1: lists("p1"), p2: lists("p2") }, ...(battle.failure === undefined ? {} : { failure: battle.failure.kind }) };
}

/** A corpus of explicit queries through the backend (a sweep): each distinct, abstentions counted, the answered ones compared. */
export function nativeQueries(h: NativeHarness, id: string, queries: readonly ParsedMechanicsQuery[]): NativeCorpusRun {
  const source = sha256Jcs(queries.map((q) => mechanicsQueryHash(q)));
  const acc = accumulator({ id, kind: "regression", seed: source, pool: source });
  addQueries(h, acc, queries, defaultOracle(h)());
  return acc.run;
}

/** The admission ledger of the backend version from its corpora (one fresh corpus, any regression corpora). */
export function nativeLedger(h: NativeHarness, runs: readonly NativeCorpusRun[]): BackendAdmission {
  return buildLedger({ level: "mechanics-query", backend: { kind: NATIVE_KIND, backend_format: h.native.backend_format, backend_commit: h.native.backend_commit }, showdown_commit: h.engine.commit, tallies: runs.map((r) => r.tally) });
}

export { COMMITTED_CORPORA, MIN_FRESH_ITEMS, freshCorpusId, freshSeed };

// ---------------------------------------------------------------- the sweeps

export interface Roster {
  id: string;
  abilities: string[];
  moves: string[];
  required_item?: string;
}

export interface NameDex {
  species: { get(id: string): { name: string; baseSpecies: string; id: string } };
  moves: { get(id: string): { name: string; category: string; type: string; priority: number; exists: boolean } };
  abilities: { get(id: string): { name: string } };
  items: { get(id: string): { name: string; exists: boolean; isGem?: boolean } };
}

const SIDE = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
const ZERO = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const STAT_POINTS = { hp: 11, atk: 11, def: 11, spa: 11, spd: 11, spe: 11 };

export function nameDex(engine: Engine, format: string): NameDex {
  return (engine.sim.Dex as unknown as { mod(m: string): NameDex }).mod(engine.sim.Dex.formats.get(format).mod);
}

const setPaste = (engine: Engine, dex: NameDex, s: { species: string; ability: string; moves: string[] }): string =>
  exportPaste(engine, [
    {
      name: "",
      species: dex.species.get(s.species).name,
      item: "",
      ability: dex.abilities.get(s.ability).name,
      moves: s.moves.map((m) => dex.moves.get(m).name),
      nature: "Hardy",
      gender: "",
      evs: STAT_POINTS,
      ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
      level: 50,
    } as PokemonSet,
  ]);

/**
 * The move sweep: every damaging move of the roster (one or two users each) against three defenders through eleven states (plain,
 * both terrains that read the move, sun, rain, one and two screens, Aurora Veil, a sleeping user and Trick Room). The roster, the
 * moves and the defenders come from the pinned vocabulary and engine; no move is named in code but the three defenders' species,
 * which are only the targets.
 */
export function moveSweep(engine: Engine, format: string): ParsedMechanicsQuery[] {
  const dex = nameDex(engine, format);
  const roster = (goldenTeamVocabulary().roster as Roster[]).filter((r) => r.required_item === undefined);
  const moves = [...new Set(roster.flatMap((r) => r.moves))].filter((m) => dex.moves.get(m).category !== "Status").sort();
  const defenders = ["garchomp", "blissey", "gengar"].map((id) => roster.find((r) => r.id === id)).filter((r): r is Roster => r !== undefined);
  const states: { state: { weather?: string; terrain?: string; trick_room?: boolean; sides?: object[] }; status?: string }[] = [
    { state: {} },
    { state: { terrain: "psychicterrain" } },
    { state: { terrain: "grassyterrain" } },
    { state: { weather: "sunnyday" } },
    { state: { weather: "raindance" } },
    { state: { sides: [{}, { reflect: true }] } },
    { state: { sides: [{}, { reflect: true, light_screen: true }] } },
    { state: { sides: [{}, { aurora_veil: true }] } },
    { state: {}, status: "slp" },
    { state: { trick_room: true } },
  ];
  const out: ParsedMechanicsQuery[] = [];
  for (const move of moves) {
    for (const user of roster.filter((r) => r.moves.includes(move)).slice(0, 2)) {
      for (const d of defenders) {
        for (const st of states) {
          try {
            const side = (i: number) => ({ ...SIDE, ...((st.state.sides?.[i] as object | undefined) ?? {}) });
            const query = readMechanicsQuery({
              schema_version: 1,
              data_class: "synthetic",
              format_id: format,
              query: {
                kind: "damage",
                attacker: { set: setPaste(engine, dex, { species: user.id, ability: user.abilities[0] as string, moves: [move] }), boosts: ZERO, status: st.status ?? null, hp: null, mega: false },
                defender: { set: setPaste(engine, dex, { species: d.id, ability: d.abilities[0] as string, moves: [d.moves[0] as string] }), boosts: ZERO, status: null, hp: null, mega: false },
                move,
                state: { weather: st.state.weather ?? null, terrain: st.state.terrain ?? null, trick_room: st.state.trick_room ?? false, sides: [side(0), side(1)] },
              },
            });
            out.push(query);
          } catch {
            // the roster cannot hold that set
          }
        }
      }
    }
  }
  return out;
}

/**
 * The move sweep once more with the steps the hit loop runs before the damage, so every move, those that end the screens among them, meets
 * every screen with them; then the same for each move whose type has a gem the format allows, its user holding that gem.
 */
export function hitStepsSweep(engine: Engine, format: string): ParsedMechanicsQuery[] {
  const dex = nameDex(engine, format);
  const gems = new Set((goldenTeamVocabulary() as unknown as { items: string[] }).items.filter((item) => dex.items.get(item).isGem === true));
  const withSteps = (query: ParsedMechanicsQuery, item?: string): ParsedMechanicsQuery => {
    const asked = structuredClone(query) as unknown as { query: { attacker: { set: string }; hit_steps?: true } };
    if (item !== undefined) asked.query.attacker.set = exportPaste(engine, importPaste(engine, asked.query.attacker.set).map((one) => ({ ...one, item })));
    asked.query.hit_steps = true;
    return readMechanicsQuery(asked);
  };
  return moveSweep(engine, format).flatMap((query) => {
    const gem = `${dex.moves.get((query.query as { move: string }).move).type.toLowerCase()}gem`;
    return [withSteps(query), ...(gems.has(gem) ? [withSteps(query, dex.items.get(gem).name)] : [])];
  });
}

/**
 * The speed sweep: `n` seeded random `speed_order` queries over valid sets of the roster (the pinned validator judges each set), their
 * abilities and items (the speed-relevant ones weighted), Mega-capable species and stones, statuses, stages, HP, fields, Trick Room and
 * Tailwind, with priority moves and switches. A function of `(engine, format, n, seed)` alone.
 */
export function speedSweep(engine: Engine, format: string, n: number, seed: number): ParsedMechanicsQuery[] {
  let state = seed >>> 0;
  const rnd = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const pick = <T>(xs: readonly T[]): T => xs[Math.floor(rnd() * xs.length)] as T;
  const dex = nameDex(engine, format);
  const vocab = goldenTeamVocabulary() as unknown as { roster: Roster[]; items: string[] };
  const roster = vocab.roster;
  const validator = engine.sim.TeamValidator.get(format);
  // Speed-relevant items by the engine's own data: those with a speed hook would need a list; the weighted picks are plain ids the engine checks exist.
  const itemPool = vocab.items.filter((i) => dex.items.get(i).exists);
  const pool: { paste: string; moves: string[]; stone: boolean }[] = [];
  const make = (stone: boolean): { paste: string; moves: string[]; stone: boolean } | null => {
    const r = pick(roster.filter((x) => (x.required_item !== undefined) === stone));
    const base = stone ? dex.species.get(dex.species.get(r.id).baseSpecies) : null;
    const baseRoster = base === null ? null : roster.find((x) => x.id === base.id);
    if (stone && baseRoster === undefined) return null;
    const moves = [...new Set([pick(r.moves), pick(r.moves), pick(r.moves), pick(r.moves)])];
    const item = r.required_item ?? (rnd() < 0.6 ? pick(itemPool) : "");
    const ability = baseRoster ? pick(baseRoster.abilities) : pick(r.abilities);
    const set = { name: "", species: base === null ? dex.species.get(r.id).name : base.name, item: item === "" ? "" : dex.items.get(item).name, ability: dex.abilities.get(ability).name, moves: moves.map((m) => dex.moves.get(m).name), nature: pick(["Timid", "Jolly", "Brave", "Quiet", "Hardy", "Relaxed"]), gender: "", evs: { ...STAT_POINTS, spe: Math.floor(rnd() * 32) }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 } as PokemonSet;
    if ((validator.validateSet(structuredClone(set), {}) ?? []).length > 0) return null;
    return { paste: exportPaste(engine, [set]), moves, stone };
  };
  const setOf = (stone: boolean): { paste: string; moves: string[]; stone: boolean } => {
    const own = pool.filter((p) => p.stone === stone);
    if (own.length > 400) return pick(own);
    for (;;) {
      const made = make(stone);
      if (made !== null) {
        pool.push(made);
        return made;
      }
    }
  };
  const out: ParsedMechanicsQuery[] = [];
  while (out.length < n) {
    const sides: object[][] = [[], []];
    const moves: string[][][] = [[], []];
    const stones: boolean[][] = [[], []];
    for (let s = 0; s < 2; s++) {
      const count = rnd() < 0.7 ? 2 : 1;
      for (let i = 0; i < count; i++) {
        const stone = rnd() < 0.45 && !stones[s]?.includes(true);
        const set = setOf(stone);
        sides[s]?.push({ set: set.paste, boosts: { ...ZERO, spe: rnd() < 0.25 ? Math.floor(rnd() * 13) - 6 : 0 }, status: rnd() < 0.2 ? pick(["par", "brn", "slp", "psn", "tox", "frz"]) : null, hp: rnd() < 0.3 ? 1 + Math.floor(rnd() * 100) : null, mega: stone && rnd() < 0.5 });
        moves[s]?.push(set.moves);
        stones[s]?.push(set.stone);
      }
    }
    const actions: object[] = [];
    for (let s = 0; s < 2; s++) {
      const mine = sides[s] as { mega: boolean }[];
      for (let i = 0; i < mine.length; i++) {
        const declaredMega = (mine[i] as { mega: boolean }).mega;
        const move = rnd() < 0.15 ? null : pick(moves[s]?.[i] as string[]);
        actions.push({ side: s, position: i, move, mega: move !== null && !declaredMega && (stones[s]?.[i] as boolean) && rnd() < 0.5 });
      }
    }
    const side = () => ({ aurora_veil: rnd() < 0.05, light_screen: rnd() < 0.05, reflect: rnd() < 0.05, tailwind: rnd() < 0.2 });
    try {
      const query = readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: format, query: { kind: "speed_order", sides, actions, state: { weather: rnd() < 0.4 ? pick(["sunnyday", "raindance", "sandstorm", "snowscape"]) : null, terrain: rnd() < 0.3 ? pick(["grassyterrain", "psychicterrain", "electricterrain", "mistyterrain"]) : null, trick_room: rnd() < 0.2, sides: [side(), side()] } } });
      out.push(query);
    } catch {
      // a combination the contract refuses
    }
  }
  return out;
}

/** A refusal as a reason word: the entity, pair or kind count the router named. */
export function refusalReason(refusal: NonNullable<Refusal>): string {
  if ("entity" in refusal) return `ledger:${refusal.entity}`;
  if ("pair" in refusal) return `ledger:${refusal.pair[0]}|${refusal.pair[1]}`;
  return `ledger:kinds=${refusal.kinds}`;
}
