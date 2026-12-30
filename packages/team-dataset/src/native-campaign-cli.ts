// The commands of the native campaign (`scripts/native-campaign.ts`; docs/architecture/native-battle.md):
//
//   shard  --fork-commit SHA --shard K/S --battles N [--from F] --out SHARD.jsonl [--max-turns 100] [--pool fixtures|dataset:DIR] (--dataset DIR is dataset:DIR) [--native-python PY --native-data DIR --native-module DIR]
//          battles K, K+S, ... below N of the fresh corpus: each recorded on the unmodified pinned engine, replayed on the native backend
//          natural-seed and forced-draw, compared at every step; one compact line per battle, each naming the corpus it was drawn from
//          (fork commit, pool, format, turn cap). Resumable: lines already in --out are kept if they are of this corpus and shard
//          (a line of another corpus, or another shard's, is an error, never skipped), and a torn last line is cut off first.
//   ledger --fork-commit SHA --shards A.jsonl,B.jsonl --battles N --out LEDGER.jsonl --report REPORT.json [--regression]
//          the level-2 ledger (tier by the corpus: provisional, or full at 200,000 battles with the classes, audits and a learned pair) from the shards in battle order (the same bytes whatever shards the battles came from), after
//          holding every line to the corpus (source, seed and teams recomputed from the draw), the committed battles as a regression
//          corpus (natural-seed), and a counts report with the f estimate (in-sample). With --targeted-shards T.jsonl,... --targeted-battles M the
//          targeted battles are one more regression corpus; a scripted corpus of 20,000 battles or more is refused without them. A
//          combination reached fewer than five times is in the report with its count, and with its reason if the engine or the reviewed file has one.
//   shard --targeted ... the same command for the targeted battles: battle i is made for combination i mod N of config/differential/targeted-interactions.v6.json.
//          Shard K/S holds the combinations K, K+S, ...; each is played until five of its battles reached it, or its battles below --battles run out.
//   coverage --fork-commit SHA --shards T.jsonl,... --battles M --out COVERAGE.json
//          the targeted battles alone: their differences, and per combination how many battles were drawn, reached it, and saw the reactor act between two hits.
//   refusals --fork-commit SHA --out FILE, with a shard's pool and native options
//          asks the native engine once which teams of the pool it refuses, for the shards that are then given --refusals FILE. A file that is there
//          and still holds is kept. A shard refuses a file made with another dataset, native build or engine commit.
//   check  --fork-commit SHA --shards A.jsonl,... --from F --battles N --declared-last L --campaign-commit SHA --admission-hash HASH --out RESULT.json, with the pair's options
//          the result of the check of a run's native engine with the run's own model (`NativeCheckResult`): battles F to N - 1 of the range the rule keeps
//          for it, all of them that model's (`shard` plays them with --from in that range). Whether it is a pass is the training loop's to say.
//
// The fork commit is the code that ran: the fork checkout's HEAD must be it (the audits are hashes of its files), and the native module
// must have been built from it (`make ninjask` writes `build.json` beside the module). The backends of an admission are judged ones:
// `judge` is `all` (checked), never `none`.
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, readdirSync, readFileSync, truncateSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { parseArgs } from "node:util";
import { admissionHash, admissionLines, FRESH_BATTLES, type Json, jcs, nativeCheckResultText, sha256Jcs } from "@areneon/differential";
import { type BattleBackend, battleCorpusSummary, type BattleCorpus, type BattleTrace, addBattles, type ShownTable } from "@areneon/differential/battle";
import { DEFAULT_NATIVE_THREADS, type Judge, NATIVE_BATTLE_FORMAT, nativeBattleBackend, nativeServerCommand } from "@areneon/native-engine-bridge";
import { type BeliefFeaturesFactory, type Engine, committedBattles, engineDataPath, type GenerationTeamPool, teamHash, loadEngine, PINNED_NINJASK_COMMIT, type SheetBuilder } from "@areneon/showdown-bridge";
import { createBeliefFeatures } from "./belief-features.ts";
import { buildRecordProblem } from "./native-build-record.ts";
import { armPoolDetail, parsePoolSpec, PoolSpecError } from "./native-engine-arm-cli.ts";
import { campaignEvidence, type PairCampaignPart, readPairCampaignState } from "./pair-campaign-files.ts";
import { assertComparingCode, buildHash, ledgerSourcesHash, madeWith, reviewedBuilds } from "./native-campaign-made-with.ts";
import { checkOfLedger, checkOne, checkPairTestSources, pairException, type PairTests, pairTestFloors, readPairTests } from "./native-check-report.ts";
import { OWN_MODEL_MIXES, ownModelCheckResult } from "./native-check-two.ts";
import { type BlockCounts, inRange, loadNativeCheckRule, type NativeCheckRule, sumBlocks } from "./native-check-rule.ts";
import { filterRefused, type NativeRefusal, type RefusedSummary, refusalsOf } from "./native-campaign-refusal.ts";
import { readRefusedTeams, type RefusalBasis, RefusedTeamsError, writeRefusedTeams } from "./native-campaign-refused-teams.ts";
import { freshSpec, loadInteractionClasses, newBattleCorpus, poolHash, traceOf } from "./differential-battle.ts";
import { type FreshMix } from "./differential-battle.ts";
import { assertTargetedEnough, loadTargetedReasons, nextTry, type Reached, reachedOf, TARGETED_FORMAT, targetedCoverage, targetedPool, targetedSpec, triesOf } from "./differential-targeted.ts";
import { loadTargetedList, targetedListHash } from "./differential-targeted-list.ts";
import { openFormatOfPair, PAIR_MIXES, pairActorFactory, type PairIdentity, readPairIdentity, readPairIdentityFile } from "./native-campaign-pair.ts";
import { openFrozenPair } from "./frozen-pair.ts";
import { auditHashes, battleVerifier, type ExpectedBattle, targetedCorpus, type CampaignBattle, campaignBattle, CampaignError, type CampaignLine, type CampaignSource, campaignLedger, campaignSeed, shownSpeciesHash, isUnplayable, ledgerCounts, pairBlocks, reRecordAll, PAIR_ACTOR_FORFEIT, UNPLAYABLE_ENGINE_ERROR, unplayableBattles, unplayableClaim, unplayableVerifier, type UnplayableBattle } from "./native-campaign.ts";
import { shownSpecies } from "../../public-state/src/index.ts";

const FORMAT = ACTIVE_FORMAT;
/** The program through which the native module is asked. */
const SERVER = new URL("../../native-engine-bridge/python/battle_server.py", import.meta.url);
const OPTIONS = {
  "fork-commit": { type: "string" },
  shard: { type: "string" },
  // The first battle a shard plays (default 0): a corpus extended past an earlier campaign's `--battles` plays only the added battles; the ledger takes every line.
  from: { type: "string", default: "0" },
  shards: { type: "string" },
  battles: { type: "string" },
  out: { type: "string" },
  report: { type: "string" },
  "max-turns": { type: "string", default: "100" },
  dataset: { type: "string" },
  // The team pool the battles are drawn from (#1607): `fixtures` (default) or `dataset:<dir>` (a verified dataset's dev and training splits, never validation).
  pool: { type: "string" },
  regression: { type: "boolean" },
  "fork-dir": { type: "string" },
  "native-python": { type: "string" },
  "native-data": { type: "string" },
  "native-module": { type: "string" },
  "native-start-ms": { type: "string", default: "30000" },
  // Shards only: what the step `refusals` wrote. Absent: the shard asks the engine about every team itself, as the ledger always does.
  refusals: { type: "string" },
  "native-threads": { type: "string", default: String(DEFAULT_NATIVE_THREADS) },
  // The learned pair's sampled play as a fourth mix (#1607): a run directory (read only), its generation (default the newest committed
  // one), the Python that runs the policy worker and the engine-data table the pair's checkpoints were made for.
  "pair-run-dir": { type: "string" },
  "pair-generation": { type: "string" },
  "pair-member": { type: "string" },
  "pair-python": { type: "string" },
  "pair-engine-data": { type: "string" },
  // The pair learned on real teams. Only the check with the run's own model takes one: its battles are on generated teams, and its files stay beside the run.
  "pair-real-teams": { type: "boolean" },
  // The pair's identity as a file (what `areneon_ml.loop.pair_identity` prints): the source of a shard of scripted battles, with no run directory and no worker.
  "pair-identity": { type: "string" },
  // What the pair's test command measured (`pair-tests/1`). A campaign with a learned pair starts only on a pass of exactly this pair; the battles the
  // pair is tested on are of a range of their own (`battle_ranges` of the rule) and need none.
  "pair-tests": { type: "string" },
  // Ledger step: the files those results were computed from (T1's health report, T2's evaluation record, T3's shards, separated by commas), held to the
  // hashes the results name. A test whose files are not given is `not_given` in the report, and the ledger is provisional.
  "pair-tests-health": { type: "string" },
  "pair-tests-evaluation": { type: "string" },
  "pair-tests-shards": { type: "string" },
  // Check step: the last battle that was declared before the first was played, the checkout that plays them, and the ledger the run started with.
  "declared-last": { type: "string" },
  "campaign-commit": { type: "string" },
  "admission-hash": { type: "string" },
  // Ledger step: the list (`files.json`) of the pair's campaign (`areneon_ml.loop.pair_campaign`). Needed as soon as a shard holds a battle of the
  // pair: only a campaign that passed is evidence, and every file of it must be one the list names.
  "pair-campaign": { type: "string" },
  // Where the approved feature-set rebind records are read from (default config/identity): a pair named for the old pin's feature set runs at this pin only through one (#1636). A test or a smoke points it at a temporary directory.
  "feature-rebind-dir": { type: "string" },
  // Where the approved encoder rebind records are read from for the pair's identity (default config/identity; a test points it at a temporary directory).
  "encoder-rebind-dir": { type: "string" },
  // The targeted battles (`differential-targeted.ts`): a shard of them, or for the ledger step their shard files and the --battles they were played with.
  targeted: { type: "boolean" },
  "targeted-shards": { type: "string" },
  "targeted-battles": { type: "string" },
} as const;

/** The engine threads a run gets unless it says otherwise (always set: `RAYON_NUM_THREADS`). */
export const NATIVE_THREADS_DEFAULT = OPTIONS["native-threads"].default;

export class CampaignUsageError extends Error {
  override name = "CampaignUsageError";
}

const count = (name: string, text: string | undefined, min: number): number => {
  const value = Number(text);
  if (text === undefined || !/^\d+$/.test(text) || value < min || !Number.isSafeInteger(value)) throw new CampaignUsageError(`--${name} must be an integer of at least ${min}`);
  return value;
};

/**
 * The battles in a shard file. A torn last line (a write cut short) is dropped, and with `repair` cut off the file, so the next append
 * starts on a line of its own; a line that is not JSON anywhere else, or has no source, is an error.
 */
export function readShard(path: string, repair = false): CampaignLine[] {
  if (!existsSync(path)) return [];
  const text = readFileSync(path, "utf8");
  const whole = text.endsWith("\n") || text === "" ? text : text.slice(0, text.lastIndexOf("\n") + 1);
  if (whole !== text && repair) truncateSync(path, Buffer.byteLength(whole));
  return whole
    .split("\n")
    .filter((l) => l !== "")
    .map((l, i) => {
      let parsed: CampaignLine;
      try {
        parsed = JSON.parse(l) as CampaignLine;
      } catch {
        throw new CampaignError(`line ${i + 1} of a shard file is not JSON`);
      }
      if (typeof parsed !== "object" || parsed === null || typeof parsed.source !== "object" || parsed.source === null || !Number.isSafeInteger(parsed.index)) throw new CampaignError(`line ${i + 1} of a shard file is not a campaign battle`);
      if (isUnplayable(parsed)) assertUnplayableShape(parsed, i + 1);
      return parsed;
    });
}

/** A forfeit a line names: exactly the runner's player, request_seq, cause `crash` and the policy actor's detail. */
function forfeitOk(v: unknown): boolean {
  const f = v as Record<string, unknown> | null;
  return typeof f === "object" && f !== null && Object.keys(f).sort().join() === "cause,detail,player,request_seq" && f.cause === "crash" && (f.player === "p1" || f.player === "p2") && typeof f.request_seq === "number" && Number.isSafeInteger(f.request_seq) && f.request_seq >= 0 && typeof f.detail === "string" && /^no candidate features: [a-z_]+$/.test(f.detail);
}

/** An unplayable line is exactly `{source, index, unplayable: {phase, engine_error, turn?, request_seq?}}` with the words the verifier knows: any other shape is refused. */
function assertUnplayableShape(line: UnplayableBattle, at: number): void {
  const claim = line.unplayable as unknown;
  const ok = (v: unknown): boolean => v === undefined || (typeof v === "number" && Number.isSafeInteger(v) && v >= 0);
  const c = claim as Record<string, unknown>;
  if (
    Object.keys(line).sort().join() !== "index,source,unplayable" ||
    typeof claim !== "object" ||
    claim === null ||
    !Object.keys(c).every((k) => ["phase", "engine_error", "forfeit", "turn", "request_seq"].includes(k)) ||
    c.phase !== "record" ||
    ![UNPLAYABLE_ENGINE_ERROR, PAIR_ACTOR_FORFEIT].includes(c.engine_error as string) ||
    (c.engine_error === PAIR_ACTOR_FORFEIT ? !forfeitOk(c.forfeit) : c.forfeit !== undefined) ||
    !ok(c.turn) ||
    !ok(c.request_seq)
  )
    throw new CampaignError(`line ${at} of a shard file is not an unplayable-battle line (phase record, engine_error ${UNPLAYABLE_ENGINE_ERROR}, or ${PAIR_ACTOR_FORFEIT} with its forfeit; integer turn and request_seq only)`);
}

export interface ShardPorts {
  /** Battle `index`'s trace, recorded on the pinned engine, and the milliseconds it took. */
  record(index: number): Promise<{ trace: BattleTrace; ms: number; blocks?: BlockCounts; targeted?: Reached }>;
  /** How far the last `record` got (turn and request_seq of its last finished step), read when the engine threw in it; absent: unknown. */
  progress?(): { turn?: number; request_seq?: number };
  natural: BattleBackend;
  forced: BattleBackend;
  /** The same two over the open-sheet format's export, for a corpus that has open-sheet battles: an engine process holds one format. */
  open?: { natural: BattleBackend; forced: BattleBackend };
  classes: ReturnType<typeof loadInteractionClasses>;
  /** The engine build that plays them, for a corpus that names its comparing code. */
  build_sha256?: string | undefined;
  /** The corpus every battle of this run is drawn from. */
  source: CampaignSource;
  /** The shown-species table the source names (`shown_species`); absent when it names none. */
  shown?: ShownTable;
  /** A targeted corpus: the most battles of each of its combinations. Each is played until it is reached often enough, so the shards share out combinations and not battles. */
  tries?: readonly number[];
  log?(line: string): void;
}

/** The indices a shard has left to play. It reads `lines` again after every battle: what a targeted battle reached decides whether its combination gets another. */
function* leftToPlay([k, s]: [number, number], battles: number, from: number, tries: readonly number[] | undefined, lines: ReadonlyMap<number, CampaignLine>): Generator<number> {
  if (tries === undefined) {
    // The first index of this shard at or after `from`: an extension of a corpus plays only the battles it adds, and the ledger (`campaignLedger`) takes the old and the new lines together.
    for (let index = k + Math.max(0, Math.ceil((from - k) / s)) * s; index < battles; index += s) if (!lines.has(index)) yield index;
    return;
  }
  for (let at = k; at < tries.length; at += s) {
    const played: CampaignLine[] = [];
    for (let index = nextTry(tries, at, played, battles); index !== undefined; index = nextTry(tries, at, played, battles)) {
      if (!lines.has(index)) yield index;
      played.push(lines.get(index) as CampaignLine);
    }
  }
}

/** Compare battles `k, k + s, ...` below `battles`, appending a line per battle to `out`; battles already there are kept, if they are this corpus's and this shard's. */
export async function runShard(ports: ShardPorts, shard: [number, number], battles: number, out: string, from = 0): Promise<number> {
  const [k, s] = shard;
  if (!Number.isSafeInteger(from) || from < 0 || from > battles) throw new CampaignError(`the first battle ${from} is not an integer from 0 to the ${battles} battles`);
  const mine = jcs(ports.source as unknown as Json);
  const { tries } = ports;
  if (tries !== undefined && from !== 0) throw new CampaignError("the targeted battles start at the first one");
  const done = new Map<number, CampaignLine>();
  const before = readShard(out, true);
  assertComparingCode(before, ports.source.sources_sha256);
  for (const b of before) {
    if (jcs(b.source as unknown as Json) !== mine) throw new CampaignError(`${out} holds a battle of another corpus (fork commit, pool, format, turn cap or shown-species table differ): not resumed`);
    if ((tries === undefined ? b.index : b.index % tries.length) % s !== k || b.index >= battles) throw new CampaignError(`${out} holds battle ${b.index}, which is not of shard ${k}/${s} of ${battles} battles`);
    if (b.index < from) throw new CampaignError(`${out} holds battle ${b.index}, which is below the first battle ${from}`);
    done.set(b.index, b);
  }
  let written = 0;
  for (const index of leftToPlay(shard, battles, from, tries, done)) {
    let recorded: Awaited<ReturnType<ShardPorts["record"]>>;
    try {
      recorded = await ports.record(index);
    } catch (error) {
      // ONLY the engine's own "Choices are done immediately after a request" (#1539: the referee cannot play this battle) or ONLY a pair actor's forfeit (#1684), ONLY from the record step. Anything else crashes the shard.
      const claim = unplayableClaim(error);
      if (claim === undefined) throw error;
      const { engine_error } = claim;
      const { turn, request_seq } = ports.progress?.() ?? {};
      const line: UnplayableBattle = { source: { ...ports.source }, index, unplayable: { phase: "record", engine_error, ...(claim.forfeit === undefined ? {} : { forfeit: claim.forfeit }), ...(turn === undefined ? {} : { turn }), ...(request_seq === undefined ? {} : { request_seq }) } };
      appendFileSync(out, `${JSON.stringify(line)}\n`);
      done.set(index, line);
      written += 1;
      ports.log?.(`shard ${k}/${s} battle ${index}: unplayable (${engine_error})`);
      continue;
    }
    const { trace, ms, blocks, targeted } = recorded;
    const openFormat = ports.source.actor_mix?.open_format;
    const engines = openFormat !== undefined && trace.format_id === openFormat ? ports.open : ports;
    if (engines === undefined) throw new CampaignError("an open-sheet battle needs the engines of the open-sheet format");
    const { source, index: at, ...facts } = campaignBattle(ports.source, index, trace, ports.classes, engines.natural, engines.forced, ms, ports.shown, blocks, targeted);
    const battle: CampaignBattle = { source, index: at, ...(ports.build_sha256 === undefined ? {} : { build_sha256: ports.build_sha256 }), ...facts };
    appendFileSync(out, `${JSON.stringify(battle)}\n`);
    done.set(index, battle);
    written += 1;
    ports.log?.(`shard ${k}/${s} battle ${index}: ${battle.difference === null ? "equal" : `${battle.difference.mode} ${battle.difference.kind} at step ${battle.difference.step}`}`);
  }
  return written;
}

/**
 * The pass a learned pair's battles `from` to `end - 1` are played on. The campaign's own range needs the pair's test results, every mark met (or the one missed that the rule allows this very pair),
 * so that the pair is judged before the campaign's first battle; the range the pair is tested on takes none; any other range is refused.
 */
function testsOf(rule: NativeCheckRule, values: Values, pair: PairIdentity | undefined, from: number, end: number): PairTests | undefined {
  const file = values["pair-tests"];
  if (pair === undefined) {
    if (file !== undefined) throw new CampaignUsageError("--pair-tests goes with a learned pair");
    return undefined;
  }
  const ranges = rule.battle_ranges;
  if (inRange(ranges.pair_tests, from, end)) {
    if (file !== undefined) throw new CampaignUsageError("the battles a pair is tested on take no --pair-tests");
    return undefined;
  }
  if (inRange(ranges.check_2, from, end)) {
    if (file !== undefined) throw new CampaignUsageError("the check with the run's own model takes no --pair-tests");
    return undefined;
  }
  if (!inRange(ranges.check_1, from, end)) throw new CampaignUsageError(`a learned pair's battles are ${ranges.check_1.first} to ${ranges.check_1.last}, ${ranges.check_2.first} to ${ranges.check_2.last} for the check with the run's own model, or ${ranges.pair_tests.first} to ${ranges.pair_tests.last} for its tests (--from and --battles)`);
  if (file === undefined) throw new CampaignUsageError("a campaign with a learned pair starts on the pair's passed tests: give --pair-tests (docs/native-pair-tests.md)");
  const tests = readPairTests(JSON.parse(readFileSync(file, "utf8")), pair.policy_id);
  const missed = pairTestFloors(rule, tests).filter((f) => !f.met);
  if (missed.length > 0 && pairException(rule, tests, missed) === undefined) throw new CampaignError(`the pair did not pass its tests (${missed.map((f) => f.id).join(", ")}): the campaign does not start`);
  return tests;
}

/**
 * A pair's battles are evidence only from a campaign that passed. The shards that hold one, and every file about the pair the step is given,
 * must be files the campaign's list names; leaving the list out does not let them in.
 */
function assertCampaignPassed(values: Values, shards: readonly string[], tests: readonly string[], source: CampaignSource): void {
  const mixes = source.actor_mix?.mixes ?? [];
  const asked = source.actor_mix?.pair !== undefined;
  const pairs = shards.filter((file) => {
    const lines = readShard(file);
    // A line that does not say who played cannot be told from a scripted battle, so it is refused here and never passes as one.
    if (lines.some((b) => (b.source.actor_mix?.pair !== undefined) !== asked)) throw new CampaignError(asked ? "a shard holds a battle that names no pair: it is of another corpus" : "a shard holds a battle of a pair's campaign: it is of another corpus");
    return lines.some((b) => mixes[b.index % mixes.length] === "pair");
  });
  const list = values["pair-campaign"];
  if (list === undefined) {
    if (pairs.length > 0) throw new CampaignUsageError("a ledger with battles of a pair needs the list of the pair's campaign: give --pair-campaign (docs/native-pair-campaign.md)");
    return;
  }
  const named = campaignEvidence(JSON.parse(readFileSync(list, "utf8")));
  // The list alone could be edited: the campaign's own state, which lies beside it, must be the one it names and say the same of this very pair.
  const own = join(dirname(list), "campaign.json");
  if (!existsSync(own)) throw new CampaignError("the campaign's own state (campaign.json) is not beside its list");
  const state = readPairCampaignState(JSON.parse(readFileSync(own, "utf8")));
  if (state.state !== "passed" || state.settings.policy_id !== source.actor_mix?.pair?.policy_id) throw new CampaignError("the campaign's own state is not that of a passed campaign of this pair");
  const given: Record<PairCampaignPart, readonly (string | undefined)[]> = { shards: pairs, tests, results: [values["pair-tests"]], health: [values["pair-tests-health"]], evaluation: [values["pair-tests-evaluation"]], identity: [values["pair-identity"]], state: [own] };
  for (const [part, files] of Object.entries(given)) {
    for (const file of files) {
      if (file !== undefined && !named[part as PairCampaignPart].has(createHash("sha256").update(readFileSync(file)).digest("hex"))) throw new CampaignError(`a file given for the pair (${part}) is not one its campaign's list names`);
    }
  }
}

/** The recorder of the fresh corpus's battles (a shard's, and the ledger's re-recording): the pinned engine's trace of battle `index`, and how far the last recording got. */
function recorderOf(engine: Engine, seed: string, pool: ReturnType<typeof armPoolDetail>["pool"], maxTurns: number, mixes: readonly FreshMix[] | undefined, worker: Awaited<ReturnType<typeof pairWorker>> | undefined, openFormat: string | undefined, draws: string | undefined): { record: ShardPorts["record"]; progress: NonNullable<ShardPorts["progress"]> } {
  let last: { turn?: number; request_seq?: number } = {};
  const record = async (index: number): Promise<{ trace: BattleTrace; ms: number; blocks?: BlockCounts }> => {
    last = {};
    const t0 = performance.now();
    const pair = mixes?.[index % mixes.length] === "pair";
    if (pair) await worker?.beginGame();
    const trace = await traceOf(engine, freshSpec(seed, pool, index, FORMAT, maxTurns, mixes, worker?.actors(pool.known_synthetic), openFormat, draws), { onProgress: (p) => void (last = p) });
    const blocks = pair ? worker?.blocks() : undefined;
    return { trace, ms: performance.now() - t0, ...(blocks === undefined ? {} : { blocks }) };
  };
  return { record, progress: () => last };
}

/** The targeted battles of a campaign: their corpus, what they are drawn from, and the recorder of one. */
function targetedOf(engine: Engine, fresh: CampaignSource, pool: GenerationTeamPool, maxTurns: number, limit: number | undefined) {
  const list = loadTargetedList(engine);
  const whole = targetedPool(engine, list, pool);
  const drawn = limit === undefined ? whole : { ...whole, possible: whole.possible.slice(0, limit) };
  const seed = campaignSeed({ backend_commit: fresh.fork_commit });
  const source: CampaignSource = { ...fresh, targeted: { format: TARGETED_FORMAT, list_sha256: targetedListHash(list) } };
  let last: { turn?: number; request_seq?: number } = {};
  const record: ShardPorts["record"] = async (index) => {
    last = {};
    const t0 = performance.now();
    const { spec, combination, seat } = targetedSpec(engine, seed, drawn, index, maxTurns);
    const trace = await traceOf(engine, spec, { onProgress: (p) => void (last = p) });
    return { trace, ms: performance.now() - t0, targeted: reachedOf(engine, drawn, spec, trace, combination, seat) };
  };
  const expected = (index: number): ExpectedBattle => {
    const { spec } = targetedSpec(engine, seed, drawn, index, maxTurns);
    return { seed: spec.seed, format_id: spec.format_id, team_hashes: { p1: teamHash(spec.teams.p1), p2: teamHash(spec.teams.p2) } };
  };
  return { source, drawn, reasons: loadTargetedReasons(list), record, progress: () => last, expected };
}

export type ClosableBackend = BattleBackend & { close(): void; judge?: Judge };

/** Test seams: the native backends (default: the real ones over the Python server), how many committed battles the regression corpus takes, how many combinations the targeted battles have, and the fork's build record. */
export interface CampaignSeams {
  native?: (engine: Engine, mode: "natural" | "forced", judge: Judge, format: string) => ClosableBackend;
  regression_limit?: number;
  targeted_limit?: number;
  /**
   * The engine's verdict on each team (a stand-in for asking the native engine). Absent: the native engine is asked; with `native` given and no
   * `refusals`, a stand-in backend is taken to refuse nothing and is not asked.
   */
  refusals?: (teams: readonly (readonly unknown[])[]) => (NativeRefusal | null)[];
  /** The opponent belief behind a sheet-reading pair's blocks (default: the real one). */
  belief?: BeliefFeaturesFactory;
  /** The hash of a stand-in backend's build (default: that of the native module the command names). */
  native_sha256?: string;
  /** The hash the lines name a stand-in backend's build by (default: that of the build the command names), and the reviewed builds (default: the committed list). */
  build_sha256?: string;
  reviewed_builds?: readonly string[];
}

type Values = ReturnType<typeof parseArgs<{ options: typeof OPTIONS }>>["values"];

/** The fork checkout's HEAD must be the commit the campaign names: the audits are hashes of its files. */
export function assertForkCheckout(forkDir: string, fork: string): void {
  let head: string;
  try {
    head = execFileSync("git", ["-C", forkDir, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
  } catch {
    throw new CampaignError("the fork checkout's HEAD cannot be read");
  }
  if (head !== fork) throw new CampaignError("the fork checkout is not at --fork-commit: the audit files are not the ones of that commit");
}

/** The native module's build record (`make ninjask` writes `build.json` beside the module's directory): built from this commit, from a clean checkout. */
export function assertBuildRecord(moduleDir: string, fork: string): void {
  const problem = buildRecordProblem(dirname(moduleDir), fork);
  if (problem === null) return;
  if (problem.startsWith("has no")) throw new CampaignError("the native module has no build record (build.json beside it): rebuild it with `make ninjask`");
  if (problem.includes("another commit")) throw new CampaignError("the native module was built from another commit than --fork-commit");
  throw new CampaignError("the native module was built from a fork checkout with uncommitted changes");
}

/** A backend of an admission is a judged one: `judge: none` lists candidates without verdicts, which is for played games, never evidence. */
export function assertJudged(backend: { judge?: Judge }): void {
  if (backend.judge !== undefined && backend.judge !== "all") throw new CampaignError("an admission is built from backends that judge every candidate (judge all)");
}

/** Where the checkout's own build of the engine lies: what a shard plays with unless `--native-module` and `--native-data` say otherwise. */
const builtModule = (repoRoot: string): { module: string; data: string } => ({ module: join(repoRoot, ".tmp/ninjask/python"), data: join(repoRoot, ".tmp/ninjask/data") });

function nativeOf(engine: Engine, values: Values, repoRoot: string, seams: CampaignSeams, mode: "natural" | "forced", format: string = FORMAT): ClosableBackend {
  let backend: ClosableBackend;
  if (seams.native !== undefined) backend = seams.native(engine, mode, "all", format);
  else {
    const python = values["native-python"];
    const built = builtModule(repoRoot);
    const data = values["native-data"] ?? built.data;
    const mod = values["native-module"] ?? built.module;
    if (python === undefined) throw new CampaignUsageError("--native-python is required");
    assertBuildRecord(mod, values["fork-commit"] as string);
    backend = nativeBattleBackend(engine, { command: nativeServerCommand({ repoRoot, python, module: mod, data, format, threads: count("native-threads", values["native-threads"], 1) }), backend_commit: values["fork-commit"] as string, mode, judge: "all", start_ms: count("native-start-ms", values["native-start-ms"], 1) });
  }
  assertJudged(backend);
  return backend;
}

function parse(argv: readonly string[]): { mode: string; values: Values } {
  const [mode, ...rest] = argv;
  try {
    return { mode: mode ?? "", values: parseArgs({ args: rest, options: OPTIONS }).values };
  } catch (error) {
    throw new CampaignUsageError((error as Error).message);
  }
}

/** The engine's refusals of a pool's teams: the pool without them, and what was left out (`undefined` when nothing was). Typed, derived from the engine, never from a list here. */
function refusedFrom(engine: Engine, { pool, dataset_hash }: ReturnType<typeof armPoolDetail>, values: Values, repoRoot: string, seams: CampaignSeams): { pool: ReturnType<typeof armPoolDetail>["pool"]; refused?: RefusedSummary } {
  if (values.refusals !== undefined) return filterRefused(pool, readRefusedTeams(values.refusals, basisOf(engine, pool, dataset_hash, values, repoRoot, seams), pool.hashes.length));
  const ask = verdictsOf(engine, values, repoRoot, seams);
  return ask === undefined ? { pool } : filterRefused(pool, ask(pool.teams));
}

/** Who answers "does the engine refuse this team": the seam, the native engine, or nobody (a stand-in backend with no seam refuses nothing). */
function verdictsOf(engine: Engine, values: Values, repoRoot: string, seams: CampaignSeams): ((teams: readonly (readonly unknown[])[]) => (NativeRefusal | null)[]) | undefined {
  if (seams.refusals !== undefined) return seams.refusals;
  if (seams.native !== undefined) return undefined;
  return (teams) => {
    const backend = nativeOf(engine, values, repoRoot, seams, "natural");
    try {
      return refusalsOf(backend, teams as never);
    } finally {
      backend.close();
    }
  };
}

/** What the verdict on this pool depends on, worked out here and never read from a file that claims it. */
function basisOf(engine: Engine, pool: GenerationTeamPool, dataset_hash: string, values: Values, repoRoot: string, seams: CampaignSeams): RefusalBasis {
  const built = builtModule(repoRoot);
  return {
    showdown_commit: engine.commit,
    fork_commit: values["fork-commit"] as string,
    native_sha256: seams.native_sha256 ?? nativeHash(repoRoot, { module: values["native-module"] ?? built.module, data: values["native-data"] ?? built.data }),
    server_sha256: createHash("sha256").update(readFileSync(SERVER)).digest("hex"),
    format_id: FORMAT,
    dataset_hash,
    pool_hash: poolHash(pool),
  };
}

/** The step `refusals`: the verdict file, made unless the one that is there still holds. */
function makeRefusals(engine: Engine, { pool, dataset_hash }: ReturnType<typeof armPoolDetail>, values: Values, repoRoot: string, seams: CampaignSeams): { teams: number; refused: number; kept: boolean } {
  const out = values.out as string;
  const basis = basisOf(engine, pool, dataset_hash, values, repoRoot, seams);
  const said = (verdicts: readonly (NativeRefusal | null)[], kept: boolean) => ({ teams: verdicts.length, refused: verdicts.filter((v) => v !== null).length, kept });
  try {
    return said(readRefusedTeams(out, basis, pool.hashes.length), true);
  } catch (error) {
    if (!(error instanceof RefusedTeamsError)) throw error;
  }
  const ask = verdictsOf(engine, values, repoRoot, seams);
  if (ask === undefined) throw new CampaignUsageError("refusals needs an engine that can be asked");
  const verdicts = ask(pool.teams);
  writeRefusedTeams(out, basis, verdicts);
  return said(verdicts, false);
}

/** What a campaign in this checkout plays with: the engine commit it pins, and one hash over the built module and its data (by where they lie here, and wherever they lie: `build_sha256`, which a ledger names). */
export interface CampaignHost {
  fork_commit: string;
  native_sha256: string;
  build_sha256: string;
}

/** The hash of the build a step plays with; a stand-in backend has one of its own. */
function buildOf(values: Values, repoRoot: string, seams: CampaignSeams): string {
  const built = builtModule(repoRoot);
  return seams.build_sha256 ?? (seams.native === undefined ? buildHash({ module: values["native-module"] ?? built.module, data: values["native-data"] ?? built.data }) : sha256Jcs("stand-in"));
}

/** One hash over a built module and its data; what a start leaves behind is no part of it. */
function nativeHash(repoRoot: string, built: { module: string; data: string }): string {
  if (!existsSync(built.module)) throw new CampaignError("the native module is not installed");
  const files = [built.data, built.module].flatMap((dir) =>
    readdirSync(dir, { recursive: true, withFileTypes: true }).filter((e) => e.isFile() && !e.parentPath.includes("__pycache__")).map((e) => join(e.parentPath, e.name)),
  );
  return sha256Jcs(Object.fromEntries(files.map((file) => [relative(repoRoot, file), createHash("sha256").update(readFileSync(file)).digest("hex")])));
}

/** The `host` step, for a command that starts shards: this file alone knows the engine's name and place. */
export function campaignHost(repoRoot: string): CampaignHost {
  return { fork_commit: PINNED_NINJASK_COMMIT, native_sha256: nativeHash(repoRoot, builtModule(repoRoot)), build_sha256: buildHash(builtModule(repoRoot)) };
}

export async function runCampaign(argv: readonly string[], repoRoot: string, log: (line: string) => void = () => undefined, seams: CampaignSeams = {}): Promise<unknown> {
  const { mode, values } = parse(argv);
  if (mode === "host") return campaignHost(repoRoot);
  if (mode !== "shard" && mode !== "ledger" && mode !== "coverage" && mode !== "check" && mode !== "refusals") throw new CampaignUsageError("campaign: shard | ledger | coverage | check | refusals | host");
  const fork = values["fork-commit"];
  if (fork === undefined || !/^[0-9a-f]{40}$/.test(fork)) throw new CampaignUsageError("--fork-commit is 40 lower-case hex digits");
  const battles = mode === "refusals" ? 0 : count("battles", values.battles, 1);
  if (values.refusals !== undefined && mode !== "shard") throw new CampaignUsageError("--refusals goes with shard only: every other step asks the native engine itself");
  if (values.out === undefined) throw new CampaignUsageError("--out is required");
  const maxTurns = count("max-turns", values["max-turns"], 1);
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  if (values.pool !== undefined && values.dataset !== undefined) throw new CampaignUsageError("--pool or --dataset, not both (--dataset DIR is --pool dataset:DIR)");
  let poolSpec: ReturnType<typeof parsePoolSpec>;
  try {
    poolSpec = parsePoolSpec(values.pool ?? (values.dataset === undefined ? undefined : `dataset:${values.dataset}`));
  } catch (error) {
    if (error instanceof PoolSpecError) throw new CampaignUsageError(error.message);
    throw error;
  }
  const targetedOnly = values.targeted === true;
  if (targetedOnly && (mode === "ledger" || values["pair-run-dir"] !== undefined || values["pair-identity"] !== undefined)) throw new CampaignUsageError("--targeted goes with shard and coverage, and with no learned pair");
  if (mode === "ledger" && (values["targeted-shards"] === undefined) !== (values["targeted-battles"] === undefined)) throw new CampaignUsageError("--targeted-shards and --targeted-battles go together");
  // The mode's own arguments are checked before the engine is asked anything (the refused teams are drawn from the native engine).
  if (mode === "shard") {
    const [k, s] = (values.shard ?? "").split("/").map(Number) as [number, number];
    if ((values.shard ?? "").split("/").length !== 2 || !Number.isSafeInteger(k) || !Number.isSafeInteger(s) || s < 1 || k < 0 || k >= s) throw new CampaignUsageError("--shard is K/S with 0 <= K < S");
  } else if (mode === "coverage") {
    if (values.shards === undefined) throw new CampaignUsageError("coverage needs --shards");
  } else if (mode === "check") {
    if (values.shards === undefined || values["pair-run-dir"] === undefined || values["declared-last"] === undefined) throw new CampaignUsageError("check needs --shards, --declared-last and the pair's --pair-run-dir");
    if (!/^[0-9a-f]{40}$/.test(values["campaign-commit"] ?? "") || !/^[0-9a-f]{64}$/.test(values["admission-hash"] ?? "")) throw new CampaignUsageError("check needs --campaign-commit (40 hex digits) and --admission-hash (64)");
  } else if (mode !== "refusals" && (values.shards === undefined || values.report === undefined)) throw new CampaignUsageError("ledger needs --shards and --report");
  const detail = armPoolDetail(engine, poolSpec.kind === "dataset" ? poolSpec.dir : undefined);
  const { dataset_hash, excluded_teams, excluded_abilities } = detail;
  // The teams the native engine refuses are left out of the corpus (counted, with their entities): they play on Showdown in training, and the ledger re-derives this set.
  if (mode === "refusals") return makeRefusals(engine, detail, values, repoRoot, seams);
  const { pool, refused } = refusedFrom(engine, detail, values, repoRoot, seams);
  const classes = loadInteractionClasses();
  // The pair's identity is read (never written) from the run directory in both modes: the shards record it, the ledger checks it.
  const pairDir = values["pair-run-dir"];
  // The generation is named, never "the newest": a run that advances must not change what a resumed shard was drawn from. A population's
  // member is named too (the reader refuses such a run without one); a run of a single lineage has none.
  if (pairDir !== undefined && (values["pair-generation"] === undefined || values["pair-python"] === undefined)) throw new CampaignUsageError("--pair-run-dir needs --pair-generation and --pair-python");
  const identityFile = values["pair-identity"];
  if (identityFile !== undefined && pairDir !== undefined) throw new CampaignUsageError("--pair-identity or --pair-run-dir, not both");
  if (pairDir === undefined && (values["pair-generation"] !== undefined || values["pair-member"] !== undefined || values["pair-python"] !== undefined)) throw new CampaignUsageError("--pair-generation, --pair-member and --pair-python go with --pair-run-dir");
  const from = mode === "shard" || mode === "check" ? count("from", values.from, 0) : 0;
  const rule = loadNativeCheckRule();
  // The check with the run's own model: that model plays every battle of the range. The run goes on meanwhile and deletes the generation's games.
  const own = (identityFile ?? pairDir) !== undefined && inRange(rule.battle_ranges.check_2, from, battles);
  if (own && pairDir === undefined) throw new CampaignUsageError("the check with the run's own model needs --pair-run-dir: it holds no scripted battle");
  if (mode === "check" && !own) throw new CampaignUsageError(`check takes battles ${rule.battle_ranges.check_2.first} to ${rule.battle_ranges.check_2.last} (--from and --battles)`);
  const real = values["pair-real-teams"] === true;
  if (real && !own) throw new CampaignUsageError("--pair-real-teams is for the check with the run's own model only");
  const pair = identityFile !== undefined ? readPairIdentityFile(identityFile) : pairDir === undefined ? undefined : readPairIdentity(pairDir, count("pair-generation", values["pair-generation"], 0), values["pair-member"] ?? null, values["pair-python"] as string, values["pair-engine-data"] ?? engineDataPath(FORMAT), values["encoder-rebind-dir"], own, real);
  const mixes: readonly FreshMix[] | undefined = pair === undefined ? undefined : own ? OWN_MODEL_MIXES : PAIR_MIXES;
  // A pair that reads the opponent sheet plays half of its battles with open sheets, as its run trains on both kinds.
  const openFormat = pair === undefined ? undefined : openFormatOfPair(pair);
  const draws = pair === undefined ? undefined : rule.scripted_draws;
  const tests = testsOf(rule, values, pair, from, battles);
  const [t1, t2, t3] = [values["pair-tests-health"], values["pair-tests-evaluation"], values["pair-tests-shards"]?.split(",")];
  if ((t1 ?? t2 ?? t3) !== undefined && (mode === "shard" || tests === undefined)) throw new CampaignUsageError("--pair-tests-health, --pair-tests-evaluation and --pair-tests-shards go with the ledger step's --pair-tests");
  const testSources = mode === "shard" || tests === undefined ? undefined : checkPairTestSources(tests, { ...(t1 === undefined ? {} : { t1 }), ...(t2 === undefined ? {} : { t2 }), ...(t3 === undefined ? {} : { t3 }) });
  // The engine's shown-species table: a hidden forme (Greninja-Bond, printed as Greninja) exercises the set's species, so its evidence counts.
  const shown: ShownTable = { shown_as: shownSpecies(FORMAT) };
  // The battles of the check with the run's own model make no ledger, and a run does not check the comparing code.
  const sources_sha256 = own ? undefined : ledgerSourcesHash(repoRoot);
  const build_sha256 = own || mode === "coverage" ? undefined : buildOf(values, repoRoot, seams);
  const source: CampaignSource = { fork_commit: fork, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: maxTurns, shown_species: shownSpeciesHash(shown), ...(refused === undefined ? {} : { refused }), ...(pair === undefined ? {} : { actor_mix: { mixes: [...(mixes as readonly string[])], pair, draws: rule.scripted_draws, ...(openFormat === undefined ? {} : { open_format: openFormat }), ...(tests === undefined ? {} : { pair_tests_sha256: sha256Jcs(tests as unknown as Json) }) } }), ...(sources_sha256 === undefined ? {} : { sources_sha256 }) };
  /** The targeted battles in `files`, held to their corpus; an unplayable one is recorded again. */
  const targetedFrom = async (files: string, wanted: number) => {
    const targeted = targetedOf(engine, source, pool, maxTurns, seams.targeted_limit);
    const lines = files.split(",").flatMap((file) => readShard(file));
    assertComparingCode(lines, sources_sha256);
    // Before anything slow: no battle is missing, whatever shard file it was in.
    const coverage = targetedCoverage(targeted.drawn, lines.map((b) => ({ index: b.index, ...(isUnplayable(b) || b.targeted === undefined ? {} : { targeted: b.targeted }) })), wanted, targeted.reasons.reasons);
    const reasons_sha256 = targeted.reasons.sha256;
    if (mode === "ledger") assertTargetedEnough(coverage, wanted);
    const reRecorded = await reRecordAll(lines, wanted, targeted.record);
    const { corpus } = targetedCorpus({ fork_commit: fork, pool_hash: source.pool_hash, list_sha256: (targeted.source.targeted as { list_sha256: string }).list_sha256, reasons_sha256, lines, classes, verify: battleVerifier(targeted.source, pool, targeted.expected), verifyUnplayable: unplayableVerifier(targeted.source, reRecorded) });
    const { rows, impossible, not_shown, short, ...counts } = coverage;
    const summary = { ...(targeted.source.targeted as object), battles: corpus.battles, steps: corpus.steps, differences: corpus.differences.length, first_differences: corpus.differences.slice(0, 20), unplayable_battles: unplayableBattles(lines, wanted), ...counts, short: short.length, short_without_reason: short.filter((s) => s.reason === undefined).length, reasons_sha256, impossible: impossible.length, not_shown: not_shown.length, coverage_sha256: sha256Jcs(coverage as unknown as Json) };
    return { corpus, coverage: { ...counts, short, impossible, not_shown, rows }, summary };
  };
  if (mode === "coverage") {
    const { coverage, summary } = await targetedFrom(values.shards as string, battles);
    writeFileSync(values.out, `${JSON.stringify({ ...summary, coverage })}\n`);
    return summary;
  }
  if (mode === "shard" && targetedOnly) {
    const [k, s] = (values.shard as string).split("/").map(Number) as [number, number];
    const targeted = targetedOf(engine, source, pool, maxTurns, seams.targeted_limit);
    const natural = nativeOf(engine, values, repoRoot, seams, "natural");
    const forced = nativeOf(engine, values, repoRoot, seams, "forced");
    try {
      return { written: await runShard({ record: targeted.record, progress: targeted.progress, natural, forced, classes, build_sha256, source: targeted.source, shown, tries: triesOf(targeted.drawn), log }, [k, s], battles, values.out, count("from", values.from, 0)) };
    } finally {
      natural.close();
      forced.close();
    }
  }
  if (mode === "shard") {
    const parts = (values.shard ?? "").split("/").map(Number);
    const [k, s] = parts as [number, number];
    // No worker, so no pair battle: battle i takes mix i mod 4, and a shard K/S with S a multiple of 4 holds the mix K mod 4 alone.
    if (identityFile !== undefined && (s % PAIR_MIXES.length !== 0 || k % PAIR_MIXES.length === PAIR_MIXES.length - 1)) throw new CampaignUsageError(`--pair-identity (no worker) takes only shards of scripted battles: --shard K/S with S a multiple of ${PAIR_MIXES.length} and K mod ${PAIR_MIXES.length} not ${PAIR_MIXES.length - 1}`);
    const seed = campaignSeed({ backend_commit: fork });
    const natural = nativeOf(engine, values, repoRoot, seams, "natural");
    const forced = nativeOf(engine, values, repoRoot, seams, "forced");
    // Only a shard that plays the pair's battles needs the open format's engines.
    const open = openFormat === undefined || pairDir === undefined ? undefined : { natural: nativeOf(engine, values, repoRoot, seams, "natural", openFormat), forced: nativeOf(engine, values, repoRoot, seams, "forced", openFormat) };
    // The pair's worker (CPU, one query at a time) lives as long as the shard; a shard without the run directory (the identity from a file) starts none.
    let worker: Awaited<ReturnType<typeof pairWorker>> | undefined;
    try {
      worker = pair === undefined || pairDir === undefined ? undefined : await pairWorker(engine, pairDir as string, values["pair-python"] as string, values["pair-engine-data"], pair, values["feature-rebind-dir"], seams.belief);
      const { record, progress } = recorderOf(engine, seed, pool, maxTurns, mixes, worker, openFormat, draws);
      const written = await runShard({ record, progress, natural, forced, ...(open === undefined ? {} : { open }), classes, build_sha256, source, shown, log }, [k, s], battles, values.out, count("from", values.from, 0));
      // Over every line of the shard, the ones an earlier process wrote included. A shard above the limit says so and is no evidence: the ledger refuses such battles.
      const blocks = pairBlocks(rule, source, readShard(values.out));
      if (blocks?.valid === false) log(`shard ${k}/${s}: INVALID, the belief refused ${blocks.refused} of ${blocks.requests} opponent sheet blocks`);
      return { written, ...(blocks === undefined ? {} : { blocks }) };
    } finally {
      natural.close();
      forced.close();
      open?.natural.close();
      open?.forced.close();
      await worker?.close();
    }
  }
  if (mode === "check") {
    const lines = (values.shards as string).split(",").flatMap((file) => readShard(file));
    let reRecorded = new Set<number>();
    if (lines.some(isUnplayable)) {
      const worker = await pairWorker(engine, pairDir as string, values["pair-python"] as string, values["pair-engine-data"], pair as PairIdentity, values["feature-rebind-dir"], seams.belief);
      try {
        reRecorded = await reRecordAll(lines, battles, recorderOf(engine, campaignSeed({ backend_commit: fork }), pool, maxTurns, mixes, worker, openFormat, draws).record);
      } finally {
        await worker.close();
      }
    }
    const result = ownModelCheckResult({ rule, source, lines, first: from, declared_last: count("declared-last", values["declared-last"], 0), last: battles - 1, classes, backend_format: NATIVE_BATTLE_FORMAT, showdown_commit: engine.commit, admission_hash: values["admission-hash"] as string, campaign_commit: values["campaign-commit"] as string, team_dataset_hash: dataset_hash, verify: battleVerifier(source, pool), verifyUnplayable: unplayableVerifier(source, reRecorded) });
    writeFileSync(values.out, nativeCheckResultText(result));
    return { battles: result.closed.battles + result.open.battles, steps: result.closed.steps + result.open.steps, differing_battles: result.differing_battles };
  }
  // A corpus that can admit is backed by the targeted battles: random play hardly ever shows what they are made for. A pair's campaign has none yet, and its report says so.
  if (values["targeted-shards"] === undefined && pair === undefined && battles >= FRESH_BATTLES.provisional) throw new CampaignUsageError(`a ledger of ${FRESH_BATTLES.provisional} battles or more needs the campaign's targeted battles: give --targeted-shards and --targeted-battles`);
  const forkDir = values["fork-dir"] ?? join(repoRoot, "vendor/ninjask");
  assertForkCheckout(forkDir, fork);
  const shardFiles = (values.shards as string).split(",");
  const fresh = shardFiles.flatMap((file) => readShard(file));
  assertCampaignPassed(values, shardFiles, t3 ?? [], source);
  // Before anything slow: a pair that played too often without its sheet is no evidence of how it plays with one.
  const taken = fresh.filter((b) => b.index < battles);
  const targetedLines = (values["targeted-shards"]?.split(",") ?? []).flatMap((file) => readShard(file));
  const made_with = madeWith([...taken, ...targetedLines], { sources_sha256: sources_sha256 as string, own_build: build_sha256 as string, reviewed: seams.reviewed_builds ?? reviewedBuilds(repoRoot, fork), own_plays: values.regression === true });
  const blocks = pairBlocks(rule, source, taken);
  if (blocks?.valid === false) throw new CampaignError(`the belief refused ${blocks.refused} of the pair's ${blocks.requests} opponent sheet blocks, more than the native check rule allows: no ledger`);
  // An unplayable claim is never trusted: each is recorded again here, and must crash with the same engine error (#1539).
  let reRecorded = new Set<number>();
  if (fresh.some((b) => isUnplayable(b) && b.index < battles)) {
    let worker: Awaited<ReturnType<typeof pairWorker>> | undefined;
    try {
      worker = pair === undefined || pairDir === undefined ? undefined : await pairWorker(engine, pairDir as string, values["pair-python"] as string, values["pair-engine-data"], pair, values["feature-rebind-dir"], seams.belief);
      reRecorded = await reRecordAll(fresh, battles, recorderOf(engine, campaignSeed({ backend_commit: fork }), pool, maxTurns, mixes, worker, openFormat, draws).record);
    } finally {
      await worker?.close();
    }
  }
  const regression: BattleCorpus[] = [];
  let regressionRefused = 0;
  if (values.regression === true) {
    const made = await regressionCorpus(engine, values, repoRoot, seams, classes);
    regression.push(made.corpus);
    regressionRefused = made.refused;
  }
  const targeted = values["targeted-shards"] === undefined ? undefined : await targetedFrom(values["targeted-shards"], count("targeted-battles", values["targeted-battles"], 1));
  if (targeted !== undefined) regression.push(targeted.corpus);
  const audits = auditHashes(forkDir);
  const check = checkOne(rule, source, taken, classes, audits, tests, testSources);
  const backend = { kind: "native-battle", backend_format: NATIVE_BATTLE_FORMAT, backend_commit: fork };
  const { ledger, corpus, native_share_ppm } = campaignLedger({ backend, showdown_commit: engine.commit, fresh, battles, pool_hash: source.pool_hash, classes, ...(pair === undefined ? {} : { actor_mix: [...new Set([...PAIR_MIXES.filter((m) => m !== "pair"), pair.policy_id])].sort() }), ...(check === undefined ? {} : checkOfLedger(check, sha256Jcs(rule as unknown as Json))), audits, made_with, regression, verify: battleVerifier(source, pool), verifyUnplayable: unplayableVerifier(source, reRecorded) });
  writeFileSync(values.out, admissionLines(ledger));
  const sum = (pick: (b: CampaignBattle) => number): number => fresh.filter((b): b is CampaignBattle => !isUnplayable(b) && b.index < battles).reduce((n, b) => n + pick(b), 0);
  const report = {
    admission_hash: admissionHash(ledger),
    tier: ledger.tier,
    audits: ledger.audits,
    made_with,
    fresh: { ...(battleCorpusSummary(corpus) as object), entities: undefined },
    // The battles the referee could not play (re-recorded above): they hold their slot, and are no compared, equal or exercising battle.
    unplayable_battles: unplayableBattles(fresh, battles),
    // The pool the ledger's fresh corpus was drawn from: the ledger's corpus names it by `pool_hash`; a router or a doc says which pool it covers from here. `dataset_hash` is report metadata (what was read); `pool_hash` is what the admission binds.
    pool: { kind: poolSpec.kind, pool_hash: source.pool_hash, dataset_hash, teams: pool.hashes.length, excluded_teams, excluded_abilities, ...(refused === undefined ? {} : { refused }) },
    ...(blocks === undefined ? {} : { pair_blocks: blocks }),
    // Who the pair is (hashes only), what it showed in its own tests, and each floor of the rule the full tier needs, met or not.
    ...(check === undefined ? {} : { pair, pair_tests: tests ?? null, pair_tests_sources: testSources ?? null, native_check_rule_sha256: sha256Jcs(rule as unknown as Json), check_1: check }),
    native_share_ppm,
    native_share_basis: "in-sample: the ledger was built from these battles, so this overstates the share of other draws of the pool",
    cost_ms: { record: sum((b) => b.ms.record), natural: sum((b) => b.ms.natural), forced: sum((b) => b.ms.forced) },
    targeted: targeted?.summary ?? null,
    regression: regression.map((c) => ({ id: c.tally.spec.id, battles: c.battles, steps: c.steps, differences: c.differences.length, ...(c.differences.length === 0 ? {} : { first_differences: c.differences.slice(0, 3) }), ...(regressionRefused === 0 ? {} : { refused_battles: regressionRefused }) })),
    ...ledgerCounts(ledger),
  };
  writeFileSync(values.report as string, `${JSON.stringify(report, null, 2)}\n`);
  return report;
}

/**
 * The pair's worker behind a frozen-pair client, read-only from the run's checkpoint store, and the actors built over it. A pair that
 * reads the opponent sheet gets blocks of exactly the source its run config names, built from each seat's own channel; `blocks` counts those of the battle begun last.
 */
export async function pairWorker(engine: Engine, runDir: string, python: string, engineData: string | undefined, pair: PairIdentity, rebindDir?: string, belief: BeliefFeaturesFactory = (context) => createBeliefFeatures(context)): Promise<{ blocks(): BlockCounts | undefined; actors(known: Parameters<typeof pairActorFactory>[0]["known_synthetic"]): ReturnType<typeof pairActorFactory>; beginGame(): Promise<void>; close(): Promise<void> }> {
  const { client, features, sheet } = await openFrozenPair({ engine, runDir, pair, python, engineData: engineData ?? engineDataPath(FORMAT), ...(rebindDir === undefined ? {} : { rebindDir }), belief });
  const builders: SheetBuilder[] = [];
  return {
    blocks: () => (sheet === undefined ? undefined : sumBlocks(builders.map((b) => b.counts()))),
    beginGame: () => {
      builders.length = 0;
      return client.beginGame();
    },
    actors: (known_synthetic) => pairActorFactory({ engine, client, policy_id: pair.policy_id, ...(features === undefined ? {} : { features }), ...(pair.play === null ? {} : { play: pair.play }), ...(sheet === undefined ? {} : { sheet, on_builder: (b: SheetBuilder) => void builders.push(b) }), known_synthetic }),
    close: () => client.close(),
  };
}

/**
 * The committed battles (random, unavailable, singles, search-fidelity, scripted) recorded on the pin and compared natural-seed: debugging evidence, never admission.
 * A battle with a team the native engine refuses is left out and counted (`refused`), as the fresh corpus's pool leaves such teams out.
 */
async function regressionCorpus(engine: Engine, values: Values, repoRoot: string, seams: CampaignSeams, classes: ReturnType<typeof loadInteractionClasses>): Promise<{ corpus: BattleCorpus; refused: number }> {
  const specs = committedBattles(["random", "unavailable", "singles", "search-fidelity", "scripted"]).slice(0, seams.regression_limit);
  const backend = nativeOf(engine, values, repoRoot, seams, "natural");
  try {
    const all: BattleTrace[] = [];
    for (const { spec } of specs) all.push(await traceOf(engine, spec));
    const ask = verdictsOf(engine, values, repoRoot, seams);
    const verdicts = ask === undefined ? undefined : ask(all.flatMap((t) => [t.teams.p1, t.teams.p2]));
    const kept = all.filter((_, i) => verdicts === undefined || (verdicts[2 * i] === null && verdicts[2 * i + 1] === null));
    const corpus = newBattleCorpus({ id: "regression-committed-battles", kind: "regression", seed: campaignSeed({ backend_commit: values["fork-commit"] as string }), pool: sha256Jcs(kept.map((t) => t.battle_id)), battles: kept.length }, classes);
    for (let first = 0; first < kept.length; first += 16) addBattles(corpus, classes, backend, kept.slice(first, first + 16), 16);
    return { corpus, refused: all.length - kept.length };
  } finally {
    backend.close();
  }
}
