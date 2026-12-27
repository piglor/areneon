// The gatherer: many finished shares become exactly the attempt that one process would have played.
//
// For an attempt it stores the order, waits until every share is finished or has failed, checks each finished share (`checkShare`), and puts their files
// together in the attempt's directory. What only the whole generation can settle is then settled over all games, by the code of a generation played in one
// process (`playNativeGeneration`): the stream in plan order, the caps on skipped games, the least number of audited decisions, the rows shadow, the re-score,
// the shadow's one sample and its one decision.
//
// A share that failed is final for its attempt: a copy that is finished later does not replace it. Its rule says how the generation goes on (`nextFollowUp`):
// under a revised ledger, on Showdown, or not at all. Which failures are still open is read from the run's event log, so a machine that takes the run over
// comes to the same answer. How shares reach the machines that play them, and what is stored where, is the `ShareSource`'s.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { LEVEL_2_RULE } from "@areneon/differential";
import { type GameEvidence, joinEvidence, readShadowEvidence, type ShadowGame, type ShadowInput, type ShadowReport, type Standing, weightedShadowSample } from "@areneon/native-engine-bridge";
import { type GamePlan, type NativeAttemptResult, type NativeGameRecord, type PlayedEntry, readShardFile, readShareFailure, readShareOrder, type ShareFailure, type ShareManifest, type ShareOrder, shareOrderHash, skipCap, type WrittenSeat } from "@areneon/showdown-bridge";
import type { NativeBackend } from "./native-host.ts";
import { DIGESTS, EVIDENCE, type NativeOrderInput, ownOrder, PRIORS, ROWS, SEATS, type ShadowReplay } from "./native-share.ts";
import { countedGames, REFUSED_GAMES } from "./refused-games.ts";
import { checkOrder, checkShare, filesUnder, type OwnOrder, reroutedGames, ShareRefusedError, unfeaturedGames } from "./share-checks.ts";
import { ShareStopError } from "./share-issues.ts";

/** Where the shares of a run come from. */
export interface ShareSource {
  /** Into how many shares a new attempt is split. */
  shares: number;
  /** The two checkpoints this machine loaded, and the commit it runs. */
  pair: ShareOrder["pair"];
  code_commit: string;
  /** The run's environment, which every share must report. */
  environment: ShareManifest["environment"];
  /** Stores the order where the attempt has none yet and hands back the stored one, which another machine may have written. */
  order(proposed: ShareOrder): Promise<ShareOrder>;
  /**
   * Resolves once every share of the order is finished or has failed, with one copy of each finished one: its manifest and the directory of its files, which is
   * on the file system of the generation's directory and is taken over. A machine that vanished has done neither: its share is played again, natively.
   * `standing` is the run's in this attempt: the ledger and the mode the shares are played under.
   */
  collect(order: ShareOrder, standing: Standing): Promise<ReadonlyMap<number, { manifest: unknown; dir: string }>>;
  /** Every failure stored for the generation, of all its attempts. */
  failures(generation: number): Promise<readonly unknown[]>;
  /** Shadow replays of games the order did not ask for, by a machine that plays them again (`replayShadowGames`). A replay that failed is missing, and the failure is stored. */
  replay(order: ShareOrder, games: readonly number[]): Promise<readonly ShadowReplay[]>;
}

/** The causes under which an attempt is voided: by its shadow (a difference, or a replay at the reference's limit) or before the shadow decides. */
const VOIDED: ReadonlySet<string> = new Set(["shadow_difference", "reference_limit", "canary_failure", "host_failure"]);

/** What an open failure asks for: native play ends (`rows`: and what was played natively before is in doubt), the host failed, or nothing but a stop. */
export type FollowUp = "canary" | "rows" | "host" | "stop";

/**
 * What the stored failures still ask for, when attempt `attempt` is the running one; null when each has had its consequence. A failure counts whenever it
 * arrives, also after its attempt was voided. A difference the shadow found in the running attempt is not in the answer: it is decided from the evidence.
 */
export function nextFollowUp(standing: Standing, generation: number, attempt: number, failures: readonly ShareFailure[]): FollowUp | null {
  const events = standing.events.filter((event) => event.generation === generation);
  const halted = events.some(({ cause }) => cause === "canary_failure");
  const has = (rule: ShareFailure["rule"]): boolean => failures.some((failure) => failure.rule === rule);
  const doubtful = standing.history.some((played) => played.generation < generation && !standing.tainted.includes(played.generation));
  if (has("rows_difference") && (!halted || doubtful)) return "rows";
  if ((has("tensor_difference") || has("canary_failure")) && !halted) return "canary";
  if (has("host_failure") && standing.mode === "native") return "host";
  if (has("other")) return "stop";
  // A difference is answered by whatever voided its attempt. Every share is waited for before that, so one of an attempt nothing voided is a second copy's.
  const answered = new Set(events.filter(({ cause }) => VOIDED.has(cause)).map((event) => event.attempt));
  return failures.some((failure) => failure.rule === "shadow_difference" && failure.attempt < attempt && !answered.has(failure.attempt)) ? "stop" : null;
}

export interface GatherInput extends Omit<NativeOrderInput, "pair" | "code_commit"> {
  source: ShareSource;
  plan: readonly GamePlan[];
  audit: ShareOrderAudit;
  /** The attempt's directory, with an empty `episodes/`. */
  dir: string;
  /** Where the re-score looks for the attempt's played priors. */
  priors_dir: string;
  /** Where the generation keeps the records of its refused games. */
  refused_dir: string;
  /** A game's entities, for the shadow sample's weights. */
  entities_of: (entry: GamePlan) => string[];
}
export type ShareOrderAudit = Extract<ShareOrder["play"], { kind: "native" }>["audit"];

/** The shares of an attempt, put together. */
export interface Gathered {
  entries: PlayedEntry[];
  /** The games the shares sent to Showdown because the native engine offered a wrong list in them, or its host could not build their feature rows. */
  rerouted: ReadonlySet<number>;
  /** Those of them that went there because the native host could not build their feature rows, each with the rule that failed. */
  unfeatured: ReadonlyMap<number, string>;
  /** Null for an attempt without a native game. */
  native: {
    audit: ShareOrderAudit;
    written: NativeAttemptResult;
    recorded: Map<number, NativeGameRecord["decisions"]>;
    /** The ids of the native games that were played to an end. */
    ended: Set<string>;
    evidence: Map<string, GameEvidence>;
  } | null;
  order: ShareOrder;
}
/** Some shares failed and others found a shadow difference: of this attempt only their evidence is kept. */
export type ShadowOnly = { differs: Map<string, GameEvidence> };

/** The failures stored for the generation up to this attempt, each read and of this run. */
export async function storedFailures(source: ShareSource, own: Pick<ShareOrder, "run_key" | "generation" | "attempt">): Promise<ShareFailure[]> {
  const failures = (await source.failures(own.generation)).map(readShareFailure);
  if (failures.some((failure) => failure.run_key !== own.run_key)) throw new ShareRefusedError("other-run");
  if (failures.some((failure) => failure.generation !== own.generation || failure.attempt > own.attempt)) throw new ShareRefusedError("other-attempt");
  return failures;
}

/** Orders an attempt, waits for its shares and puts them together. `followUp` when a failed share decides instead. */
export async function gatherAttempt(input: GatherInput): Promise<Gathered | ShadowOnly | { followUp: FollowUp }> {
  const { source, standing, attempt, backend } = input;
  const generation = input.options.generation;
  const asker = { ...input, pair: source.pair, code_commit: source.code_commit };
  const own = await ownOrder(asker);
  const open = async (): Promise<ShareFailure[]> => storedFailures(source, own);
  const before = nextFollowUp(standing, generation, attempt, await open());
  if (before !== null) return { followUp: before };

  const order = readShareOrder(await source.order(await propose(input, own)));
  checkOrder(order, own);
  const finished = await source.collect(order, standing);
  const failures = await open();
  const hash = await shareOrderHash(order);
  const failed = failures.filter((failure) => failure.attempt === attempt);
  if (failed.some((failure) => failure.order_hash !== hash || failure.share >= order.shares)) throw new ShareRefusedError("other-order");

  const evidence = new Map<string, GameEvidence>();
  const checked: { manifest: ShareManifest; dir: string }[] = [];
  let differs = false;
  const failedAs = new Map([...failed].sort((a, b) => Number(b.rule === "shadow_difference") - Number(a.rule === "shadow_difference")).map((failure) => [failure.share, failure.rule])); // of two, the one beside a shadow difference
  // A tensor that differs, told by a manifest instead of a failure, is one all the same.
  let tensor = false;
  for (let share = 0; share < order.shares; share++) {
    const copy = finished.get(share);
    const rule = failedAs.get(share);
    if (rule !== undefined && rule !== "shadow_difference") continue;
    if (copy === undefined) throw new ShareStopError(rule === undefined ? "a share is neither finished nor failed" : "a shadow difference was reported without its evidence");
    try {
      const manifest = await checkShare(copy.manifest, { order, own, share, environment: environmentOf(source, order), dir: copy.dir, differing: true });
      const found = manifest.play.kind === "native" ? shareEvidence(manifest, copy.dir, backend) : [];
      const difference = found.some((one) => one.difference !== null);
      if (rule !== undefined && !difference) throw new ShareStopError("a shadow difference was reported without its evidence");
      differs ||= difference;
      for (const one of found) evidence.set(one.game, one);
      checked.push({ manifest, dir: copy.dir });
    } catch (error) {
      if (!(error instanceof ShareRefusedError) || (error.rule !== "audit-difference" && error.rule !== "extra-audit-difference")) throw error;
      tensor = true;
    }
  }
  // The shadow's decision first: its evidence is of this attempt. Any other failure still stands when the next attempt is about to be ordered.
  const after = nextFollowUp(standing, generation, attempt, failures);
  // A wrong tensor that no stored failure tells would be forgotten with this attempt, so it is acted on now, as in one process, where it comes before the shadow.
  if (tensor && after === null) return { followUp: "canary" };
  const lacking = checked.length < order.shares;
  if (differs && (after !== null || lacking)) return { differs: evidence };
  if (after !== null) return { followUp: after };
  if (lacking) throw new ShareStopError("a share of an attempt on Showdown failed");
  return merge(input, order, checked, evidence, own);
}

async function propose(input: GatherInput, own: Awaited<ReturnType<typeof ownOrder>>): Promise<ShareOrder> {
  const { play, ...rest } = own;
  const { source, standing, backend, plan, entities_of, audit } = input;
  const base = { schema_version: 1 as const, data_class: "synthetic" as const, ...rest, shares: Math.min(source.shares, plan.length) };
  if (play.kind === "showdown") return { ...base, play };
  const native = new Set(play.native_games);
  const games = plan.filter(({ game }) => native.has(game));
  const sample = new Set(weightedShadowSample(games.map((entry) => ({ id: backend.id(entry), entities: entities_of(entry) })), standing.ledger, LEVEL_2_RULE, standing.routing.routing_format));
  return { ...base, play: { kind: "native", backend_commit: play.backend_commit, admission_hash: play.admission_hash, audit, shadow_games: games.filter((entry) => sample.has(backend.id(entry))).map(({ game }) => game) } };
}

/** A manifest of Showdown play names nothing of the inference service. */
function environmentOf(source: ShareSource, order: ShareOrder): ShareManifest["environment"] {
  if (order.play.kind === "native") return source.environment;
  const { graph_config_hash: _graph, r_inv: _gate, ...environment } = source.environment;
  return environment;
}

/** The evidence a share left, which must say what its manifest says. */
function shareEvidence(manifest: ShareManifest, dir: string, backend: NativeBackend): GameEvidence[] {
  const { shadow } = manifest.play as Extract<ShareManifest["play"], { kind: "native" }>;
  const evidence = readShadowEvidence(readFileSync(join(dir, EVIDENCE), "utf8"));
  const ids = (of: (one: GameEvidence) => boolean): string => evidence.filter(of).map(({ game }) => game).sort().join();
  const said = (games: readonly number[]): string => games.map((game) => backend.id({ game })).sort().join();
  const agrees = ids((one) => !one.limited) === said(shadow.replayed) && ids((one) => one.limited) === said(shadow.reference_limit) && ids((one) => one.difference !== null) === said(shadow.differing);
  if (!agrees || evidence.reduce((sum, { steps }) => sum + steps, 0) !== shadow.steps) throw new ShareStopError("a share's shadow evidence is not what its manifest says");
  return evidence;
}

/** Moves the shares' files into the attempt's directory and joins what they left. */
function merge(input: GatherInput, order: ShareOrder, shares: readonly { manifest: ShareManifest; dir: string }[], evidence: Map<string, GameEvidence>, own: OwnOrder): Gathered {
  const { dir, backend, plan } = input;
  const seeds = new Map(plan.map(({ game, seed }) => [game, seed]));
  const entries: PlayedEntry[] = [];
  const seats = new Map<number, WrittenSeat[]>();
  const recorded = new Map<number, NativeGameRecord["decisions"]>();
  const rerouted = new Set<number>();
  const unfeatured = new Map<number, string>();
  let audited = 0;
  for (const { manifest, dir: from } of shares) {
    for (const game of reroutedGames(manifest, order, own, from)) rerouted.add(game);
    for (const [game, why] of unfeaturedGames(manifest, order, own, from)) unfeatured.set(game, why);
    const rows = readShardFile(join(from, ROWS)) as PlayedEntry[];
    checkRows(rows, manifest, seeds, from);
    entries.push(...rows);
    if (manifest.play.kind === "native") {
      audited += manifest.play.audit.checked;
      for (const line of readShardFile<{ game: number; seats: WrittenSeat[] }>(join(from, SEATS))) seats.set(line.game, line.seats);
      for (const line of readShardFile<{ game: number; decisions: NativeGameRecord["decisions"] }>(join(from, DIGESTS))) recorded.set(line.game, line.decisions);
    }
    for (const path of filesUnder(from)) {
      const [top] = path.split("/");
      if (top === "episodes" || top === "spool" || top === "features") take(join(from, path), join(dir, path));
      else if (top === REFUSED_GAMES) takeRecord(join(from, path), join(input.refused_dir, path.slice(REFUSED_GAMES.length + 1)));
      else if (top === PRIORS) take(join(from, path), join(input.priors_dir, `share-${manifest.share}-${path.slice(PRIORS.length + 1)}`));
    }
  }
  entries.sort((a, b) => a.game - b.game);
  // The row of a game that was forfeited on the native engine names no engine.
  const natives = entries.filter(({ row }) => row.engine !== "showdown");
  const asked = own.play.kind === "native" ? own.play.native_games.filter((game) => !rerouted.has(game)) : [];
  if (natives.map(({ game }) => game).join() !== asked.join()) throw new ShareStopError("a game was played by another engine than its routing gives");
  // Each share held its own skips to the cap of the whole generation; only here are they counted together.
  if (natives.filter(({ row }) => row.outcome === "skipped").length > skipCap(asked.length)) throw new ShareStopError("the shares together skipped more native games than the attempt's cap allows");
  const skipped = entries.filter(({ row }) => row.outcome === "skipped").length;
  if (rerouted.size > 0 && rerouted.size + skipped > skipCap(plan.length)) throw new ShareStopError(`the shares skipped games and sent games to Showdown: together more than the attempt's cap allows: ${countedGames(rerouted.size, unfeatured, skipped)}`);
  if (order.play.kind !== "native" || asked.length === 0) return { entries, rerouted, unfeatured, native: null, order };
  const written = natives.filter(({ row }) => row.outcome === "played").map(({ game, stored }) => {
    const kept = seats.get(game);
    if (kept === undefined || kept.map(({ hash }) => hash).join() !== (stored ?? []).map(({ hash }) => hash).join()) throw new ShareStopError("a native game's written seats are not its Episodes");
    return { plan_index: game, stored: stored ?? [], seats: kept };
  });
  return {
    entries,
    rerouted,
    unfeatured,
    order,
    native: { audit: order.play.audit, written: { games: written, audit: { checked: audited, mismatched: [] } }, recorded, ended: new Set(written.map(({ plan_index }) => backend.id({ game: plan_index }))), evidence },
  };
}

function checkRows(rows: readonly PlayedEntry[], { games }: ShareManifest, seeds: ReadonlyMap<number, string>, dir: string): void {
  const of = (outcome: PlayedEntry["row"]["outcome"]): string => rows.filter(({ row }) => row.outcome === outcome).map(({ game }) => game).join();
  const listed = of("played") === games.played.join() && of("forfeit") === games.forfeited.join() && of("skipped") === games.skipped.join();
  if (!listed || rows.some(({ game, row }) => row.game !== game || row.seed !== seeds.get(game))) throw new ShareStopError("a share's rows are not the games its manifest lists, with the plan's seeds");
  const stored = rows.flatMap((row) => (row.stored ?? []).map(({ hash }) => hash));
  const there = filesUnder(dir).filter((path) => path.startsWith("episodes/"));
  if (stored.map((hash) => `episodes/${hash}.json`).sort().join() !== there.sort().join()) throw new ShareStopError("a share's Episodes are not those its rows name");
  for (const hash of stored) {
    const text = readFileSync(join(dir, "episodes", `${hash}.json`), "utf8");
    if (createHash("sha256").update(text.slice(0, -1)).digest("hex") !== hash) throw new ShareStopError("an Episode is not the one its name says");
  }
}

/** The record of a refused game, which the machine that played it may have put there before: its name holds its hash. */
function takeRecord(from: string, to: string): void {
  if (existsSync(to)) rmSync(from);
  else take(from, to);
}

function take(from: string, to: string): void {
  if (existsSync(to)) throw new ShareStopError("two shares hold the same file");
  mkdirSync(dirname(to), { recursive: true });
  renameSync(from, to);
}

/**
 * Has the games replayed that the shadow will sample and no share replayed (one the order asked for was forfeited or skipped): the sample is drawn as in one
 * process, over the native games that were played to an end. Before the last look at the failures, because a replay plays its share again and can fail.
 */
export async function replayMissing(gathered: Gathered, games: readonly ShadowGame[], standing: Standing, source: ShareSource, plan: readonly GamePlan[], backend: Pick<NativeBackend, "id">): Promise<void> {
  if (gathered.native === null) return;
  const { evidence } = gathered.native;
  const drawn = new Set(weightedShadowSample(games, standing.ledger, LEVEL_2_RULE, standing.routing.routing_format));
  const missing = plan.filter((entry) => drawn.has(backend.id(entry)) && !evidence.has(backend.id(entry))).map(({ game }) => game);
  if (missing.length === 0) return;
  const stored = new Map(gathered.entries.map((entry) => [backend.id(entry), (entry.stored ?? []).map(({ hash }) => hash).join()]));
  for (const { evidence: one, episodes } of await source.replay(gathered.order, missing)) {
    if (stored.get(one.game) !== episodes.join()) throw new ShareStopError("a game played again for its shadow gave other Episodes");
    evidence.set(one.game, one);
  }
}

/**
 * The generation's one shadow report, from the shares' evidence. A game that was replayed beyond the sample counts when it differs: a difference that was found
 * is never dropped.
 */
export function gatheredShadow(input: ShadowInput, gathered: Gathered): ShadowReport | null {
  if (gathered.native === null) return null;
  const { evidence } = gathered.native;
  const drawn = new Set(weightedShadowSample(input.games, input.ledger, LEVEL_2_RULE, input.routing_format ?? 1));
  if ([...drawn].some((id) => !evidence.has(id))) throw new ShareStopError("a game of the shadow's sample was not replayed");
  const sample = input.games.map(({ id }) => id).filter((id) => drawn.has(id) || (evidence.get(id)?.difference ?? null) !== null);
  return joinEvidence(input, sample, evidence);
}
