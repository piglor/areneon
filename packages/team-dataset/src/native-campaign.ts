// The first campaign of the native battle backend (ADR-031 milestone M-A, #1533 part d): fresh battles recorded on the unmodified
// pinned engine and replayed on the native backend natural-seed AND forced-draw, compared at every step (ADR-031 section 2), tallied
// into the fresh corpus of a level-2 `BackendAdmission` ledger (provisional or full by the corpus, `ledgerTier`). The compact per-battle form below is what a shard writes
// so the ledger can be built from shards run apart (a battle is a function of its index alone): the team entities, the entities each
// step exercised (the present ones at step k are the team's plus every earlier or this step's exercised ones, `stepFacts`), the
// interaction classes of each step and the first difference. Nothing of a battle's lines is kept. An admission/measurement tool: no
// evaluation, progress or training path imports it (a source scan in native-engine-bridge's isolation test names the allowlist).
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { addItem, type BackendAdmission, type BackendIdentity, AUDITS_REQUIRED, buildLedger, FRESH_BATTLES, freshCorpusId, freshSeed, type ItemResult, type CorpusTally, type Json, jcs, sha256Jcs } from "@areneon/differential";
import {
  type BattleBackend,
  type BattleClassesCount,
  type BattleCorpus,
  type BattleDifference,
  type BattleTrace,
  classCounts,
  classifyStep,
  compareBattles,
  type InteractionClasses,
  newBattleCorpus,
  type Seat,
  type ShownTable,
  stepFacts,
  teamEntities,
} from "@areneon/differential/battle";
import { NATIVE_BATTLE_FORMAT, newStanding, routeGame } from "@areneon/native-engine-bridge";
import { EnumeratorDefectError, type GenerationTeamPool, teamHash, TraceRecordError } from "@areneon/showdown-bridge";
import { type FreshMix, freshSpec } from "./differential-battle.ts";
import type { Reached } from "./differential-targeted.ts";
import type { PairIdentity } from "./native-campaign-pair.ts";
import { type BlockCounts, type BlockVerdict, judgeBlocks, type NativeCheckRule, sumBlocks } from "./native-check-rule.ts";

export type Mode = "natural" | "forced";

/** The first difference of a battle: in which mode, at which step, of what kind (fixed words, never a line). */
export interface CampaignDifference {
  mode: Mode;
  kind: BattleDifference["kind"];
  step: number;
  seat: Seat | null;
  where: string;
}

/** What a shard line was drawn from: a line of another corpus (fork commit, pool, format, turn cap) is never read as this one's. */
export interface CampaignSource {
  fork_commit: string;
  pool_hash: string;
  format_id: string;
  max_turns: number;
  /**
   * The actors the corpus's battles were played by (#1607, ADR-031 erratum E31.1 `actor_mix`): the mixes battle `i` takes in turn, and for
   * the pair mix the frozen pair (checkpoints, generation, policy id). Absent: the three scripted mixes, and the line is today's bytes.
   */
  actor_mix?: ActorMixRecord;
  /**
   * The teams of the dataset's pool the native engine refuses to play, left out of the corpus (the engine's own typed refusal, re-derived by the ledger):
   * how many, and per entity how many. Absent: it refused none, and the line is today's bytes.
   */
  refused?: { teams: number; entities: { entity: string; teams: number }[] };
  /**
   * The hash (`shownSpeciesHash`) of the engine's shown-species table the battles' exercised species were read with: a switch that
   * shows the species the engine prints for the set's own (a hidden forme) exercises the set's species (`stepFacts`). Absent: the
   * species as shown, and the line is today's bytes. A ledger takes only lines of its own source, so the two readings never mix.
   */
  shown_species?: string;
  /**
   * The targeted battles (`differential-targeted.ts`): the version of their draw and actor, and the hash of the lists they are drawn from.
   * They are a corpus of their own, beside the fresh one and never part of it. Absent: a fresh battle, and the line is today's bytes.
   */
  targeted?: { format: string; list_sha256: string };
}

/** The identity of a shown-species table, as a campaign source names it: the JCS SHA-256 of its `shown_as`. */
export const shownSpeciesHash = (table: ShownTable): string => sha256Jcs(table.shown_as as unknown as Json);

/** What a shard records of its actors, so a ledger can carry it. */
export interface ActorMixRecord {
  mixes: string[];
  pair?: PairIdentity;
  /** The format half of the pair's battles are played in with open team sheets. Absent: every battle is a closed one, and the line is today's bytes. */
  open_format?: string;
  /** The word that sets the scripted battles' draws apart (`scripted_draws` of the rule). Absent in the corpora before it: they drew as a scripted corpus does. */
  draws?: string;
  /** The SHA-256 (canonical JSON) of the pair's passed tests the campaign was started on. Absent: these battles are the ones the pair is tested on. */
  pair_tests_sha256?: string;
}

/** One compared fresh battle in the compact form a shard writes (one JSON line). */
export interface CampaignBattle {
  source: CampaignSource;
  index: number;
  battle_id: string;
  /** The battle's own format; only in a corpus that has open-sheet battles. */
  format_id?: string;
  seed: string;
  team_hashes: Record<Seat, string>;
  /** Steps the trace has. */
  steps: number;
  /** The entities of both teams as brought, sorted. */
  base: string[];
  /** Per step, the sorted entities its lines exercised. */
  exercised: string[][];
  /** Per step, the interaction classes it shows. */
  classes: string[][];
  difference: CampaignDifference | null;
  /** The opponent sheet blocks both seats read in a battle of a pair that reads them; absent in every other battle, and the line is today's bytes. */
  blocks?: BlockCounts;
  /** Whether a targeted battle reached its combination, and saw the reactor act between two hits; only in the targeted corpus. */
  targeted?: Reached;
  /** Milliseconds spent recording on Showdown and replaying natural-seed and forced (informational: wall clock). */
  ms: { record: number; natural: number; forced: number };
}

/** The engine's own words for the one error a battle may end a recording with (vendor/pokemon-showdown/sim/battle.ts `makeRequest`). */
export const CHOICES_DONE_MESSAGE = "Choices are done immediately after a request";
/** The fixed word a shard line and the report use for it. */
export const UNPLAYABLE_ENGINE_ERROR = "choices-done-after-request";
/** The fixed word for a battle a pair actor forfeits while it is recorded (#1684): the runner ends a forfeit with `>forcewin`, which a trace cannot hold. */
export const PAIR_ACTOR_FORFEIT = "pair-actor-forfeit";
/**
 * The fixed word for a battle in which one of two switches of a turn is interrupted: the first Pokemon to come in must leave at once (Emergency
 * Exit after an entry hazard), and the partner's switch still waits. The engine refuses the partner's slot, but its request does not say that the
 * slot is taken, so our own list of choices offers it and the recording stops. It is a defect of that list, not of either engine.
 */
export const QUEUED_SWITCH_OFFERED = "queued-switch-offered";
export type UnplayableWord = typeof UNPLAYABLE_ENGINE_ERROR | typeof PAIR_ACTOR_FORFEIT | typeof QUEUED_SWITCH_OFFERED;
/** The forfeit a line names: the runner's record of it (a fixed word and a request number, never content). */
export interface ActorForfeit {
  player: "p1" | "p2";
  request_seq: number;
  cause: "crash";
  detail: string;
}

/**
 * A battle the referee cannot play (#1539): the unmodified pinned engine throws `Choices are done immediately after a request` while
 * RECORDING it (battle 172218 of the train-v1 campaign: Revival Blessing with the whole bench fainted lets the side `pass` its forced
 * switch, the user then faints, and the next switch request has nothing to choose; upstream has the same code). No trace exists, so the
 * line holds the index's slot and says where the recording had got to (`turn` and `request_seq` of the last step it finished, when it
 * had one). The ledger never trusts it: a verifier re-records the battle (`reRecordUnplayable`).
 */
export interface UnplayableBattle {
  source: CampaignSource;
  index: number;
  unplayable: { phase: "record"; engine_error: UnplayableWord; forfeit?: ActorForfeit; turn?: number; request_seq?: number };
}

/** A line of a shard: a compared battle or an unplayable one. */
export type CampaignLine = CampaignBattle | UnplayableBattle;

export const isUnplayable = (line: CampaignLine): line is UnplayableBattle => "unplayable" in line;

/**
 * What a shard may turn a recording failure into: ONLY the engine's one exact message, ONLY its refusal of one slot's switch to a Pokemon that a
 * waiting switch brings in, or ONLY a pair actor's own forfeit (a
 * `TraceRecordError` carrying the runner's forfeit with cause `crash` and the policy actor's `no candidate features: <code>` detail,
 * #1684: no scripted actor throws that). Any other error is no unplayable battle.
 */
export function unplayableClaim(error: unknown): { engine_error: UnplayableWord; forfeit?: ActorForfeit } | undefined {
  if (error instanceof TraceRecordError) {
    const f = error.forfeit;
    if (f === undefined || f.cause !== "crash" || (f.player !== "p1" && f.player !== "p2") || !/^no candidate features: [a-z_]+$/.test(f.detail)) return undefined;
    return { engine_error: PAIR_ACTOR_FORFEIT, forfeit: { player: f.player, request_seq: f.request_seq, cause: "crash", detail: f.detail } };
  }
  if (error instanceof EnumeratorDefectError) {
    // One slot must switch and the other passes: a pair of switches to the same slot would be another defect, and is no unplayable battle.
    const taken = error.refused.length > 0 && error.refused.every((v) => /^(pass, switch \d|switch \d, pass)$/.test(v.choice) && /^Can't switch: The Pokémon in slot \d can only switch in once$/.test(v.error));
    return taken ? { engine_error: QUEUED_SWITCH_OFFERED } : undefined;
  }
  return error instanceof Error && error.message === CHOICES_DONE_MESSAGE ? { engine_error: UNPLAYABLE_ENGINE_ERROR } : undefined;
}

export class CampaignError extends Error {
  override name = "CampaignError";
}

/**
 * The check of an unplayable claim: record the battle again (`record` is the shard's own recorder over the corpus's draw) and require the
 * same engine error. A battle that records, or fails another way, is no unplayable battle; the claim is refused.
 */
export async function reRecordUnplayable(line: UnplayableBattle, record: (index: number) => Promise<unknown>): Promise<void> {
  try {
    await record(line.index);
  } catch (error) {
    const again = unplayableClaim(error);
    if (again === undefined) throw error;
    if (again.engine_error === line.unplayable.engine_error && jcs((again.forfeit ?? null) as unknown as Json) === jcs((line.unplayable.forfeit ?? null) as unknown as Json)) return;
    throw new CampaignError(`battle ${line.index} is claimed unplayable, and its re-recording does not reproduce the claim`);
  }
  throw new CampaignError(`battle ${line.index} is claimed unplayable, and its re-recording does not crash`);
}

/** The fresh seed of the native battle backend version (ADR-030 rule 7): no fresh corpus can exist before its commit is frozen. */
export const campaignSeed = (backend: Pick<BackendIdentity, "backend_commit">): string => freshSeed({ backend_commit: backend.backend_commit, backend_format: NATIVE_BATTLE_FORMAT });

const REASON: Record<BattleDifference["kind"], "value" | "settled" | "count"> = { channel: "value", request: "value", mask: "value", draws: "value", state: "value", outcome: "value", refusal: "settled", count: "count", projection: "value" };

/**
 * An open-sheet battle shows both teams' sheets to both players, and a closed one shows none to anybody: a trace that says otherwise is of
 * another regime than its format, and no evidence.
 */
export function assertSheets(source: CampaignSource, trace: BattleTrace): void {
  const openFormat = source.actor_mix?.open_format;
  const open = openFormat !== undefined && trace.format_id === openFormat;
  if (openFormat !== undefined && !open && trace.format_id !== source.format_id) throw new CampaignError("the battle is of neither format of its corpus");
  for (const seat of ["p1", "p2"] as const) {
    const shown = trace.steps.flatMap((step) => step.channels[seat]).filter((line) => line.startsWith("|showteam|")).length;
    if (shown !== (open ? 2 : 0)) throw new CampaignError(open ? "an open-sheet battle does not show both team sheets to each player" : "a closed battle shows a team sheet");
  }
}

/** Compare one recorded trace on both native backends and keep the compact facts. */
export function campaignBattle(source: CampaignSource, index: number, trace: BattleTrace, classes: InteractionClasses, natural: BattleBackend, forced: BattleBackend, record_ms: number, shown?: ShownTable, blocks?: BlockCounts, targeted?: Reached): CampaignBattle {
  if ((shown === undefined ? undefined : shownSpeciesHash(shown)) !== source.shown_species) throw new CampaignError("the shown-species table is not the one the corpus names");
  assertSheets(source, trace);
  const time = (backend: BattleBackend): { difference: BattleDifference | null; ms: number } => {
    const t0 = performance.now();
    const [result] = compareBattles(backend, [trace], 1);
    return { difference: (result as { difference: BattleDifference | null }).difference, ms: Math.round(performance.now() - t0) };
  };
  const a = time(natural);
  const b = time(forced);
  const first = (d: BattleDifference | null, mode: Mode): CampaignDifference | null => (d === null ? null : { mode, kind: d.kind, step: d.step, seat: d.seat, where: d.where });
  const left = first(a.difference, "natural");
  const right = first(b.difference, "forced");
  const difference = left === null ? right : right === null ? left : right.step < left.step ? right : left;
  const facts = stepFacts(trace, shown);
  return {
    source: { ...source },
    index,
    battle_id: trace.battle_id,
    ...(source.actor_mix?.open_format === undefined ? {} : { format_id: trace.format_id }),
    seed: trace.seed,
    team_hashes: { p1: trace.team_hashes.p1, p2: trace.team_hashes.p2 },
    steps: trace.steps.length,
    base: teamEntities(trace).sort(),
    exercised: facts.map((f) => f.exercised),
    classes: trace.steps.map((s) => classifyStep(classes, s)),
    difference,
    ...(blocks === undefined ? {} : { blocks: { requests: blocks.requests, refused: blocks.refused } }),
    ...(targeted === undefined ? {} : { targeted: { reached: targeted.reached, fired: targeted.fired } }),
    ms: { record: Math.round(record_ms), natural: a.ms, forced: b.ms },
  };
}

/** What the draw gives a battle of an index. */
export interface ExpectedBattle {
  seed: string;
  format_id: string;
  team_hashes: Record<Seat, string>;
}

/** The seed and the teams battle `index` of a corpus must have, recomputed from the corpus's identity (`freshSpec` is the one draw). */
export function expectedBattle(source: CampaignSource, pool: GenerationTeamPool, index: number): ExpectedBattle {
  const spec = freshSpec(campaignSeed({ backend_commit: source.fork_commit }), pool, index, source.format_id, source.max_turns, source.actor_mix === undefined ? undefined : (source.actor_mix.mixes as FreshMix[]), undefined, source.actor_mix?.open_format, source.actor_mix?.draws);
  return { seed: spec.seed, format_id: spec.format_id, team_hashes: { p1: teamHash(spec.teams.p1), p2: teamHash(spec.teams.p2) } };
}

/** The check of the ledger: a line is battle `index` of THIS corpus, with the seed and the teams the draw gives (a stale, foreign or edited shard is refused). */
export function battleVerifier(source: CampaignSource, pool: GenerationTeamPool, draw: (index: number) => ExpectedBattle = (index) => expectedBattle(source, pool, index)): (b: CampaignBattle) => void {
  return (b) => {
    if (jcs(b.source as unknown as Json) !== jcs(source as unknown as Json)) throw new CampaignError(`battle ${b.index} was drawn from another corpus (fork commit, pool, format, turn cap or shown-species table differ)`);
    const want = draw(b.index);
    if (b.format_id !== (source.actor_mix?.open_format === undefined ? undefined : want.format_id)) throw new CampaignError(`battle ${b.index} is not of the format its index draws`);
    if (b.seed !== want.seed || b.team_hashes.p1 !== want.team_hashes.p1 || b.team_hashes.p2 !== want.team_hashes.p2) throw new CampaignError(`battle ${b.index} does not have the seed and teams its index draws`);
  };
}

/** Whether battle `index` of the corpus is played by a pair that reads the opponent sheet. */
export const readsSheet = (source: CampaignSource, index: number): boolean => {
  const mix = source.actor_mix;
  return mix?.pair?.sheet_hash !== undefined && mix.mixes[index % mix.mixes.length] === "pair";
};

/**
 * The blocks a sheet-reading pair's battles were played with, judged by the rule; undefined for a corpus without such a pair or none of
 * its battles. Fails closed: a battle of the pair with no counts, or counts in any other battle, is refused.
 */
export function pairBlocks(rule: NativeCheckRule, source: CampaignSource, lines: readonly CampaignLine[]): BlockVerdict | undefined {
  const found: BlockCounts[] = [];
  for (const b of lines) {
    if (isUnplayable(b)) continue;
    const { blocks } = b;
    const whole = (n: unknown): boolean => Number.isSafeInteger(n) && (n as number) >= 0;
    if (readsSheet(source, b.index) !== (blocks !== undefined) || (blocks !== undefined && (!whole(blocks.requests) || !whole(blocks.refused) || blocks.refused > blocks.requests))) {
      throw new CampaignError(`battle ${b.index} does not state the sheet blocks its players read as its corpus asks`);
    }
    if (blocks !== undefined) found.push(blocks);
  }
  return found.length === 0 ? undefined : judgeBlocks(rule, sumBlocks(found));
}

/** Re-record every unplayable line below `battles` (`reRecordUnplayable`); the indices that held up, for `unplayableVerifier`. */
export async function reRecordAll(lines: readonly CampaignLine[], battles: number, record: (index: number) => Promise<unknown>): Promise<Set<number>> {
  const held = new Set<number>();
  for (const line of lines.filter(isUnplayable)) {
    if (line.index >= battles) continue;
    await reRecordUnplayable(line, record);
    held.add(line.index);
  }
  return held;
}

/** The ledger's check of an unplayable line: of THIS corpus, and re-recorded (`reRecordAll`) to the engine error it claims. */
export function unplayableVerifier(source: CampaignSource, reRecorded: ReadonlySet<number>): (b: UnplayableBattle) => void {
  return (b) => {
    if (jcs(b.source as unknown as Json) !== jcs(source as unknown as Json)) throw new CampaignError(`battle ${b.index} was drawn from another corpus (fork commit, pool, format, turn cap or shown-species table differ)`);
    if (!reRecorded.has(b.index)) throw new CampaignError(`battle ${b.index} is claimed unplayable, and nothing re-recorded it`);
  };
}

/** The steps of a battle the campaign compared: all of them, or up to its first difference. */
export const comparedSteps = (b: CampaignBattle): number => (b.difference === null ? b.steps : b.difference.step + 1);

/** The tally items of a battle, in step order: entities present and exercised as the oracle's lines show them (`stepFacts`). */
export function campaignItems(b: CampaignBattle, firstPosition: number): ItemResult[] {
  const present = new Set(b.base);
  const out: ItemResult[] = [];
  for (let k = 0; k < comparedSteps(b); k++) {
    for (const id of b.exercised[k] as string[]) present.add(id);
    const entities = [...present].sort();
    const position = firstPosition + k;
    const d = b.difference;
    out.push({
      position,
      key: sha256Jcs({ seed: b.seed, step: k, team_hashes: b.team_hashes }),
      entities,
      exercised: b.exercised[k] as string[],
      difference: d !== null && d.step === k ? { position, reason: REASON[d.kind], field: `${d.mode}:${d.kind}:${d.seat ?? "-"}`, entities } : null,
    });
  }
  return out;
}

/** Add a battle to a corpus the way `addBattles` adds one (tally items, class counts, differences), from its compact form. */
export function addCampaignBattle(corpus: BattleCorpus, b: CampaignBattle): void {
  corpus.battles += 1;
  corpus.steps += b.steps;
  corpus.unreached += b.steps - comparedSteps(b);
  for (const item of campaignItems(b, corpus.tally.items)) {
    addItem(corpus.tally, item);
  }
  b.classes.slice(0, comparedSteps(b)).forEach((ids, step) => {
    for (const id of ids) {
      const row = corpus.classes.get(id);
      if (row === undefined) throw new CampaignError("a step shows a class the classes file does not have");
      row.tagged += 1;
      if (b.difference === null || b.difference.step !== step) row.equal += 1;
    }
  });
  if (b.difference !== null) corpus.differences.push({ battle_id: b.battle_id, kind: b.difference.kind, step: b.difference.step, seat: b.difference.seat, where: b.difference.where });
}

/** The three attestation hashes of a battle-step ledger (ADR-031 section 2), sorted: the fork's committed audit artifacts at the pinned commit. */
export const AUDIT_FILES = {
  /** The targeted scenario corpus (the hint audit's hand-built scenarios, recorded from Showdown). */
  scenarios: "tests/fixtures/areneon/scenarios.jsonl.gz",
  /** The hint-site audit: the table of every hint site of the pin with its scenario. */
  hint_audit: "docs/n1-seeds-channels-candidates.md",
  /** The sort-site audit: the sets of handlers each sorted event has, held to the export. */
  sort_audit: "tests/fixtures/areneon/handler-sets.json",
} as const;

export function auditHashes(forkDir: string): string[] {
  return Object.values(AUDIT_FILES)
    .map((file) => createHash("sha256").update(readFileSync(join(forkDir, file))).digest("hex"))
    .sort();
}

/**
 * The tier a fresh corpus can claim (ADR-031 section 2, erratum E31.1 item 4): `full` only with at least 200,000 battles, every
 * interaction class at 200 or more exercising steps and all of them equal, exactly the three audits, and a corpus that a learned pair
 * (a `policy:` id in `actor_mix`) played, and every floor of the native check rule met (`checkOne`; the pair's own tests are among them,
 * so a pair that hardly learned does not count); otherwise `provisional`. The ledger readers cannot check the classes (a ledger carries none).
 */
export function ledgerTier(corpus: { battles: number; classes: ReadonlyMap<string, BattleClassesCount>; audits: readonly string[]; actor_mix?: readonly string[] | undefined; check_met?: boolean | undefined }): "full" | "provisional" {
  const classesHold = [...corpus.classes.values()].every((c) => c.equal >= 200 && c.equal === c.tagged);
  const learned = (corpus.actor_mix ?? []).some((id) => id.startsWith("policy:"));
  return corpus.battles >= FRESH_BATTLES.full && classesHold && corpus.audits.length === AUDITS_REQUIRED && learned && corpus.check_met === true ? "full" : "provisional";
}

export interface CampaignLedgerInput {
  backend: BackendIdentity;
  showdown_commit: string;
  /** The compared and the unplayable fresh battles, any order; the first `battles` by index are taken and must be consecutive from 0 (every index is accounted for). */
  fresh: readonly CampaignLine[];
  /** How many battle slots the fresh corpus draws, `--battles`: the compared ones and the unplayable ones; the ledger's `battles` (and so the tier) counts the compared ones. */
  battles: number;
  pool_hash: string;
  classes: InteractionClasses;
  audits: readonly string[];
  /** Every actor that played the fresh corpus, sorted and unique (the ledger's `actor_mix`): the scripted mixes and the pair's policy id. Never empty when given. */
  actor_mix?: readonly string[];
  /** Whether every floor of the native check rule is met (`checkOne`). Absent: not shown, so the tier is provisional. */
  check_met?: boolean;
  /** Regression corpora (committed battles) already tallied, never admission evidence. */
  regression?: readonly BattleCorpus[];
  /** Holds every battle to the corpus (`battleVerifier`); a gap-free run of indices is not enough. */
  verify: (b: CampaignBattle) => void;
  /** Holds every unplayable line to its re-recording (`reRecordUnplayable`, awaited before): absent, an unplayable line is refused. */
  verifyUnplayable?: (b: UnplayableBattle) => void;
}

export interface CampaignResult {
  ledger: BackendAdmission;
  corpus: BattleCorpus;
  /**
   * Parts per million of the fresh battles whose every entity is admitted: the f estimate. IN-SAMPLE: the ledger was built from these
   * very battles, so it overstates the share a run on other draws of the pool would play natively.
   */
  native_share_ppm: number;
}

/** The ledger from the fresh battles in battle order (the same ledger whatever shards the battles came from). */
export function campaignLedger(input: CampaignLedgerInput): CampaignResult {
  if (input.actor_mix !== undefined && input.actor_mix.length === 0) throw new CampaignError("actor_mix names at least one actor when given");
  const sorted = [...input.fresh].sort((a, b) => a.index - b.index).slice(0, input.battles);
  if (sorted.length !== input.battles || sorted.some((b, i) => b.index !== i)) throw new CampaignError(`the shards do not hold battles 0 to ${input.battles - 1} without a gap`);
  const compared = sorted.filter((b): b is CampaignBattle => !isUnplayable(b));
  const unplayable = sorted.filter(isUnplayable);
  if (compared.length === 0) throw new CampaignError("the shards hold no compared battle");
  const seed = campaignSeed(input.backend);
  const corpus = newBattleCorpus({ id: freshCorpusId({ backend_commit: input.backend.backend_commit, backend_format: input.backend.backend_format }), kind: "fresh", seed, pool: input.pool_hash, battles: compared.length, ...(input.actor_mix === undefined ? {} : { actor_mix: [...input.actor_mix].sort() }), ...(unplayable.length === 0 ? {} : { unplayable: unplayable.map((b) => b.index) }) }, input.classes);
  for (const b of sorted) {
    if (isUnplayable(b)) {
      if (input.verifyUnplayable === undefined) throw new CampaignError(`battle ${b.index} is claimed unplayable, and nothing re-recorded it`);
      input.verifyUnplayable(b);
    } else {
      input.verify(b);
      addCampaignBattle(corpus, b);
    }
  }
  const tallies: CorpusTally[] = [corpus.tally, ...(input.regression ?? []).map((c) => c.tally)];
  const ledger = buildLedger({ level: "battle-step", backend: input.backend, showdown_commit: input.showdown_commit, tallies, tier: ledgerTier({ battles: compared.length, classes: corpus.classes, audits: input.audits, actor_mix: input.actor_mix, check_met: input.check_met }), audits: input.audits });
  const standing = newStanding(ledger);
  const native = compared.filter((b) => routeGame(standing, b.base).route === "native").length;
  return { ledger, corpus, native_share_ppm: Math.floor((native * 1_000_000) / compared.length) };
}

/**
 * The targeted battles as a regression corpus of the ledger: a difference revokes its entities, and no equal step of them ever admits one.
 * That no battle is missing is `targetedCoverage`'s to say; `verify` holds each line to the corpus. An unplayable battle is checked like a fresh one and left out.
 */
export function targetedCorpus(input: { fork_commit: string; pool_hash: string; list_sha256: string; reasons_sha256: string; lines: readonly CampaignLine[]; classes: InteractionClasses; verify: (b: CampaignBattle) => void; verifyUnplayable: (b: UnplayableBattle) => void }): { corpus: BattleCorpus; compared: CampaignBattle[] } {
  const sorted = [...input.lines].sort((a, b) => a.index - b.index);
  const compared: CampaignBattle[] = [];
  for (const b of sorted) {
    if (isUnplayable(b)) {
      input.verifyUnplayable(b);
      continue;
    }
    input.verify(b);
    if (typeof b.targeted?.reached !== "boolean" || typeof b.targeted.fired !== "boolean") throw new CampaignError(`targeted battle ${b.index} does not say whether it reached its combination`);
    compared.push(b);
  }
  if (compared.length === 0) throw new CampaignError("the targeted shards hold no compared battle");
  const corpus = newBattleCorpus({ id: "regression-targeted-battles", kind: "regression", seed: campaignSeed({ backend_commit: input.fork_commit }), pool: sha256Jcs({ list_sha256: input.list_sha256, pool_hash: input.pool_hash, reasons_sha256: input.reasons_sha256 }), battles: compared.length }, input.classes);
  for (const b of compared) addCampaignBattle(corpus, b);
  return { corpus, compared };
}

export { classCounts, newBattleCorpus };

/** The unplayable battles a report lists: each index with the engine error its re-recording gave. */
export const unplayableBattles = (lines: readonly CampaignLine[], battles: number): { index: number; engine_error: string }[] =>
  lines
    .filter(isUnplayable)
    .filter((b) => b.index < battles)
    .sort((a, b) => a.index - b.index)
    .map((b) => ({ index: b.index, engine_error: b.unplayable.engine_error }));

/** The ledger's counts for a report: entities listed and admitted (by kind), pairs listed and admitted, entities revoked. */
export function ledgerCounts(ledger: BackendAdmission): { entities: { listed: number; admitted: number; by_kind: Record<string, number> }; pairs: { listed: number; admitted: number }; revoked: number } {
  const by_kind: Record<string, number> = {};
  for (const e of ledger.entities) if (e.admitted) by_kind[e.id.slice(0, e.id.indexOf(":"))] = (by_kind[e.id.slice(0, e.id.indexOf(":"))] ?? 0) + 1;
  return {
    entities: { listed: ledger.entities.length, admitted: Object.values(by_kind).reduce((a, b) => a + b, 0), by_kind: Object.fromEntries(Object.entries(by_kind).sort(([a], [b]) => (a < b ? -1 : 1))) },
    pairs: { listed: ledger.pairs.length, admitted: ledger.pairs.filter((p) => p.admitted).length },
    revoked: ledger.revoked.length,
  };
}
