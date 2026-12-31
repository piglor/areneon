// The policy step: one decision of a trained pair, from what one player sees. It is a library function of its own, apart from the
// session that plays battles: the caller gives the player's channel up to the open request, the player's own team and a time budget,
// and gets the request's identity, every candidate with its share, the value of the state and the move. The observation, the
// candidate features and the opponent sheet are built by `policyActor`, the code training and evaluation games use, so the network
// reads the same numbers here as there. The worker stays loaded between battles.
import { existsSync, readdirSync, readFileSync, realpathSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { cosmeticForms } from "@areneon/public-state";
import {
  type Actor,
  assertPrivateRoot,
  createSheetBuilder,
  decodeRequest,
  type Engine,
  type EvaluationClient,
  type FeatureConfigs,
  type OwnChoice,
  type PlayerChannel,
  type PlaySettings,
  type PokemonSet,
  type PolicyClient,
  policyActor,
  policyId,
  readEngineDataAny,
  engineDataPath,
  resolveFormat,
  type RulesSnapshot,
  sheetRegimeOf,
  stampTeam,
  type StampedTeam,
  validateTeam,
  withWaitingSwitches,
} from "@areneon/showdown-bridge";
import { type FrozenPair, openFrozenPair, readPairIdentity } from "@areneon/team-dataset/frozen-pair";
import { playedTeam } from "./a2-episode.ts";

/** The policy step cannot be set up or asked. The message is written for the person who started the program. */
export class PolicyStepError extends Error {
  override name = "PolicyStepError";
}

/** The time budget ran out before the policy had decided. */
export class PolicyStepLateError extends PolicyStepError {
  override name = "PolicyStepLateError";
}

export interface PolicyStepInput {
  /** Names the battle. A new name starts a new game: decisions of one battle come in order, one battle at a time. */
  battle: string;
  /** The player's own channel. Its last line is the open request. */
  channel: PlayerChannel;
  /** The player's own team, as it was given to the server. */
  team: PokemonSet[];
  /** The choices the player has made in this battle, by request number (a forced switch leaves out who is coming in already). */
  own_choices: readonly OwnChoice[];
  budget_ms: number;
}

export interface PolicyStepResult {
  /** Which request this answers. An answer for another request than the open one must be dropped. */
  identity: { request_seq: number; request_hash: string; rqid?: number };
  /**
   * Every candidate in the enumerator's order, with the policy's probability in millionths (at temperature 1; rounded one by
   * one, so they need not add up to exactly 1,000,000). `pending`: the engine alone can tell whether it is legal.
   */
  candidates: { choice: string; pending: boolean; share_ppm: number }[];
  /** The value head's number for the state, in millionths, as the network gives it (it can lie outside 0 to 1,000,000). */
  value_ppm: number;
  /** The candidate the policy plays. */
  choice: string;
}

export interface PolicyStep {
  /** The pair and the way it picks: what a record names as the source of a choice. */
  readonly policy_id: string;
  decide(input: PolicyStepInput): Promise<PolicyStepResult>;
  close(): Promise<void>;
}

/** `sample` draws from the policy's probabilities, as in training. `argmax` takes the likeliest candidate. */
export type PolicyStepSampling = "sample" | "argmax";

/** What the step plays with: a started pair. `openPolicyStep` makes it from a run directory. */
export interface PolicyStepOptions {
  engine: Engine;
  snapshot: RulesSnapshot;
  format: string;
  pair: Omit<FrozenPair, "client"> & { client: StepClient };
  policy_id: string;
  play?: PlaySettings;
  sampling: PolicyStepSampling;
  /** Stands for the battle seed in the sampler: random per session and recorded, since a server battle's seed is unknown. */
  session_key: string;
}

/** What the step needs of `PolicyWorkerClient`. */
export type StepClient = EvaluationClient & Pick<PolicyClient, "featureSet" | "sheetSource"> & { beginGame(): Promise<void>; close(): Promise<void> };

type Asked = Omit<PolicyStepResult, "identity">;

/** One battle: its seat's actor, and what the worker answered last. */
interface Game {
  battle: string;
  actor: Actor;
  answer: Asked | undefined;
  /** The decision before, until it has really ended: a late one still holds the worker. */
  before: Promise<unknown>;
}

const REQUEST = "|request|";

/** The policy step on a started pair. */
export function policyStep(options: PolicyStepOptions): PolicyStep {
  const { engine, snapshot, format, pair, policy_id, play, sampling, session_key } = options;
  const { client, features, sheet } = pair;
  const resolved = resolveFormat(engine, format, snapshot);
  const { manifest } = resolved;
  // A person can bring what no training team has, such as a Zoroark in disguise, and still wants an answer in that turn.
  const live: FeatureConfigs | undefined = features === undefined ? undefined : { ...features, take_flagged: true };
  let game: Game | undefined;
  let games = 0;

  /** A copy of the team as the format plays it, which is what a training game's seat has: the validator fills in what a team file may leave out, such as the level. */
  const asPlayed = (given: PokemonSet[]): PokemonSet[] => {
    const team = structuredClone(given);
    const { valid, problems } = validateTeam(engine, resolved, team);
    if (!valid) throw new PolicyStepError(`the team is not allowed in ${format}: ${problems.join("; ")}`);
    return team;
  };

  const newGame = ({ battle, channel, team: given }: PolicyStepInput): Game => {
    const team = asPlayed(given);
    const made: Game = { battle, answer: undefined, before: client.beginGame(), actor: undefined as unknown as Actor };
    const previewed = channel.lines.filter((line) => line.startsWith(`|poke|${channel.player === "p1" ? "p2" : "p1"}|`)).length;
    // One forward pass gives the shares, the value and the draw: the actor's question goes out as an `evaluate` query.
    const asking: PolicyClient = {
      featureSet: client.featureSet ?? null,
      sheetSource: client.sheetSource ?? null,
      ask: async (name, query) => {
        const { sampling: asked } = query;
        const pick = asked.kind === "sample" ? { u: asked.u, ...(asked.temperature_ppm === undefined ? {} : { temperature_ppm: asked.temperature_ppm }), ...(asked.truncation === undefined ? {} : { truncation: asked.truncation }) } : undefined;
        // The reader keeps the second of two alike Pokémon as an entry after the previewed ones; the network has a place for those only.
        const { opponent_sheet: seen } = query;
        const sheeted = seen === undefined ? {} : { opponent_sheet: { ...seen, slots: seen.slots.slice(0, previewed) as typeof seen.slots } };
        const { prior_ppm, value_ppm, choice: drawn } = await client.evaluate(name, { ...query, ...sheeted, sampling: { kind: "evaluate", ...(pick === undefined ? {} : { pick }) } });
        const candidates = query.candidates.map(({ choice, pending }, i) => ({ choice, pending, share_ppm: prior_ppm[i] as number }));
        const choice = drawn ?? candidates.reduce((best, next) => (next.share_ppm > best.share_ppm ? next : best)).choice;
        made.answer = { candidates, value_ppm, choice };
        return { choice } as Awaited<ReturnType<PolicyClient["ask"]>>;
      },
    };
    games += 1;
    // The server takes nicknames off, so the team goes in under the names the channel shows.
    const own: StampedTeam = playedTeam(stampTeam(team as StampedTeam["team"], new Set()), channel.lines);
    made.actor = policyActor({
      client: asking,
      battle,
      player: channel.player,
      team: own,
      manifest,
      channel_class: channel.data_class,
      seed: session_key,
      game: games,
      policy_id,
      sampling,
      ...(play === undefined || sampling === "argmax" ? {} : { play }),
      ...(live === undefined ? {} : { features: { configs: live } }),
      ...(sheet === undefined ? {} : { sheet: { builder: createSheetBuilder(sheet, sheetRegimeOf(manifest.showdown_commit, manifest.format_id)) } }),
      engine,
    });
    return made;
  };

  const step = async (playing: Game, { channel, own_choices }: PolicyStepInput): Promise<PolicyStepResult> => {
    const { lines, player } = channel;
    const last = lines.at(-1);
    if (last?.startsWith(REQUEST) !== true) throw new PolicyStepError("the channel does not end at a request, so there is nothing to decide");
    const request = withWaitingSwitches(decodeRequest(last.slice(REQUEST.length)), lines, own_choices);
    const request_seq = lines.filter((line) => line.startsWith(REQUEST)).length;
    playing.answer = undefined;
    await playing.actor({ ...request, request_seq }, { player, channel: lines });
    const { request_hash, rqid } = request;
    return { identity: { request_seq, request_hash, ...(rqid === undefined ? {} : { rqid }) }, ...(playing.answer as unknown as Asked) };
  };

  return {
    policy_id,
    decide(input) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      let given_up = false;
      const tooLate = (): PolicyStepLateError => new PolicyStepLateError(`the policy did not decide within ${Math.round(input.budget_ms)} ms`);
      const late = new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          given_up = true;
          reject(tooLate());
        }, Math.max(0, input.budget_ms));
      });
      const run = async (): Promise<PolicyStepResult> => {
        if (game?.battle !== input.battle) game = newGame(input);
        const playing = game;
        const decided = playing.before.then(() => {
          // It waited for its turn past its own time: nobody wants the answer any more.
          if (given_up) throw tooLate();
          return step(playing, input);
        });
        // The next decision of this battle waits for this one's real end. A failed decision does not end the game; a failed start does.
        playing.before = Promise.allSettled([playing.before, decided]).then(([start]) => {
          if (start.status === "rejected") throw start.reason;
        });
        playing.before.catch(() => undefined);
        return decided;
      };
      return Promise.race([run(), late]).finally(() => clearTimeout(timer));
    },
    close: () => client.close(),
  };
}

export interface OpenPolicyStepOptions {
  engine: Engine;
  snapshot: RulesSnapshot;
  format: string;
  /** The training run's directory. Only read. */
  runDir: string;
  /** Default: the newest finished generation. */
  generation?: number;
  /** A population run's member. */
  member?: string;
  /** The Python interpreter with the project's packages. */
  python: string;
  sampling: PolicyStepSampling;
  session_key: string;
  /**
   * Also take a run that learned on real teams, whose networks are private. The value is the only folder such a run may lie below. The
   * run's own folder must be open to its owner alone, and an agent's session needs the owner's permission. Absent: a private run is refused.
   */
  private_root?: string;
}

export interface OpenedPolicyStep extends PolicyStep {
  generation: number;
}

/** Load a run's trained pair and give its policy step. Every refusal is a `PolicyStepError` in plain words. */
export async function openPolicyStep(options: OpenPolicyStepOptions): Promise<OpenedPolicyStep> {
  const { engine, snapshot, format, runDir, member, python, sampling, session_key, private_root } = options;
  if (private_root !== undefined) assertPrivateRun(runDir, private_root);
  if (!existsSync(python)) throw new PolicyStepError(`the Python environment is missing (${python}): run "make setup" first`);
  if (!existsSync(join(runDir, "run-config.json"))) throw new PolicyStepError(`${runDir} is not a training run: it has no run-config.json`);
  let trained: unknown;
  try {
    trained = (JSON.parse(readFileSync(join(runDir, "run-config.json"), "utf8")) as { format_id?: unknown }).format_id;
  } catch {
    // Without the cause: a parse error quotes the file.
    throw new PolicyStepError("the run's run-config.json cannot be read");
  }
  if (trained !== format) throw new PolicyStepError(`the network was trained for ${String(trained)}, and the battle is ${format}`);
  const generation = options.generation ?? newestGeneration(runDir);
  try {
    // A long run deletes the games and the learner's state of its older generations; the network needs neither.
    const identity = readPairIdentity(resolve(runDir), generation, member ?? null, python, engineDataPath(format), undefined, true, private_root !== undefined);
    const pair = await openFrozenPair({ engine, runDir, pair: identity, python });
    const policy_id = sampling === "sample" ? identity.policy_id : policyId(identity.checkpoints, "argmax", {}, identity.features_hash ?? undefined);
    const step = policyStep({ engine, snapshot, format, pair, policy_id, ...(identity.play === null ? {} : { play: identity.play }), sampling, session_key });
    if (private_root === undefined) return { ...step, generation };
    const decide: PolicyStep["decide"] = (input) => step.decide(input).catch((error: Error) => Promise.reject(error instanceof PolicyStepLateError ? error : new PolicyStepError(withoutHashes(error.message))));
    return { ...step, decide, generation };
  } catch (error) {
    // Without the cause: it holds the first wording.
    if (private_root !== undefined) throw new PolicyStepError(`the network of generation ${generation} cannot be used: ${withoutHashes((error as Error).message)}`);
    throw new PolicyStepError(`the network of generation ${generation} cannot be used: ${(error as Error).message}`, { cause: error });
  }
}

/** A run that may be private is taken from below `root` only, and only if nobody but its owner can open its folder. */
function assertPrivateRun(runDir: string, root: string): void {
  try {
    // The real path: a link cannot lead out of the folder.
    if (assertPrivateRoot(resolve(runDir)).startsWith(realpathSync(root) + sep)) return;
  } catch {
    // The same words for every reason.
  }
  throw new PolicyStepError("a private run is loaded only from a folder below private-data/ of this checkout that is no link and that only you can open (mode 0700)");
}

/** A message about a private run, without any hash: one of them could be a team's or a team snapshot's. */
const withoutHashes = (message: string): string => message.replace(/[0-9a-f]{12,}/gi, "(hash)");

/** The highest generation that has its manifest, which is written when a generation is finished. */
function newestGeneration(runDir: string): number {
  const root = join(runDir, "generations");
  const found = (existsSync(root) ? readdirSync(root) : []).filter((name) => /^g\d{6}$/.test(name) && existsSync(join(root, name, "manifest.json"))).map((name) => Number(name.slice(1)));
  if (found.length === 0) throw new PolicyStepError(`${runDir} has no finished generation yet`);
  return Math.max(...found);
}

/**
 * The Pokémon of `team` the network has no row for, by name. A forme that only looks different (a Florges of another colour)
 * is read as its base species, so it is not one of them.
 */
export function unknownPokemon(engine: Engine, format: string, team: readonly PokemonSet[]): string[] {
  const table = readEngineDataAny(JSON.parse(readFileSync(engineDataPath(format), "utf8")));
  const known = new Set([...table.species.map((s) => s.id), ...Object.keys(cosmeticForms(format, undefined, engine.commit))]);
  const id = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");
  return team.map((set) => set.species).filter((species) => !known.has(id(species)));
}
