import { basename, isAbsolute, join, relative, resolve } from "node:path";
import { parseArgs } from "node:util";
import type { LocalServer, LaunchOptions, RuntimeCopy, RuntimeCopyOptions } from "@areneon/local-server";
import {
  ACTIVE_FORMAT,
  type Engine,
  EpisodeError,
  importPaste,
  type PokemonSet,
  resolveFormat,
  type RulesSnapshot,
  stampTeam,
  teamSheetsOf,
  validateTeam,
} from "@areneon/showdown-bridge";
import { SERVER_TIMER_TICK } from "./deadline.ts";
import { a2Episode, A2EpisodeError, ACTOR_RULE_POLICY_ID, type A2EpisodeOptions, timerRulesOf } from "./a2-episode.ts";
import { assertOwnPaths, assertOwnRun } from "./own-paths.ts";
import { type OpenedPolicyStep, type OpenPolicyStepOptions, unknownPokemon } from "./policy-step.ts";
import type { A2BattleRecord, A2BotOptions, A2SessionResult, SessionLog, SessionPolicy } from "./session.ts";
import { type BotTeam, changeTeamOnRequest, chooseBotTeam, type TeamMenuOptions, teamStatus } from "./team-menu.ts";

/** What the CLI runs on; `scripts/a2-bot.ts` wires the real ones. */
export interface CliDeps {
  engine: Engine;
  snapshot: RulesSnapshot;
  readFile(path: string): string;
  createRuntimeCopy(options: RuntimeCopyOptions): RuntimeCopy;
  launch(options: LaunchOptions): Promise<LocalServer>;
  runBot(options: A2BotOptions): Promise<A2SessionResult>;
  /** Loads a trained network (`openPolicyStep`). */
  openPolicy(options: Omit<OpenPolicyStepOptions, "python">): Promise<OpenedPolicyStep>;
  /** The run that finished a generation for `format` last, among the usual places (`newestRun`): the private ones only when asked for. */
  newestRun(format: string, privateRun: boolean): string | undefined;
  /** Whether an agent's session runs the program: it gets no private run, does not even look for one, and reads no team or run below a `private-data/`. */
  agentSession: boolean;
  /**
   * What the menu of the bot's team needs, for a format. Present only when a person sits at a terminal: then the program asks for
   * the team unless `--team` names one, and takes another between battles.
   */
  menu?: ((format: string) => Pick<TeamMenuOptions, "input" | "madeUp" | "folder">) | undefined;
  /** The bot's team when none is named and nobody can be asked: a legal synthetic one for the active regulation. */
  defaultTeam: string;
  /** A fresh random key for the session's draws. */
  sessionKey(): string;
  /** Registers `handler` for SIGINT and SIGTERM; returns the unregister function. */
  onSignal(handler: (signal: string) => void): () => void;
  /** Creates `dir` (and parents) with the permission bits `mode`. */
  makeDir(dir: string, mode: number): void;
  /** Writes `data` to the new file `path` with the permission bits `mode`. */
  writeFile(path: string, data: string, mode: number): void;
  /** The checkout: an `--out` inside it is refused unless the data class is synthetic. */
  repoRoot: string;
  /** The gitignored `private-data/` of the checkout: records of any data class may go here. */
  privateDataDir: string;
  /** Where records go without `--out`: a directory of `privateDataDir`. */
  defaultOutDir: string;
  /** Milliseconds since the epoch, for record file names. */
  now(): number;
  stdout(line: string): void;
  stderr(line: string): void;
}

/** The name the person plays under when they choose none. The web client asks a password for a registered name, so it is one nobody had registered. */
export const DEFAULT_NAME = "Areneon-human";

export const USAGE = `usage: a2-bot [--challenger NAME] [--team PASTE]
              [--run-dir DIR] [--private-run] [--generation N] [--member ID] [--likeliest]
              [--no-network]
              [--format ID] [--port N] [--runtime-root DIR] [--out DIR]

Starts the pinned Showdown server on 127.0.0.1 and the A2 sparring bot on it.
The bot accepts a Bo1 challenge from NAME only (default ${DEFAULT_NAME}). Ctrl-C stops
the bot and the server. At a terminal the program asks for the bot's team, and
t and Enter changes it between battles. Without --team and a terminal the bot has
a synthetic team.

The bot plays the trained network of the training run --run-dir, by default the
run below .tmp/runs that finished a generation last: its
newest finished generation, or --generation N (and --member ID of a run that
trains several). It draws its moves from the network's probabilities, as in
training; --likeliest makes it take the likeliest move every time. If the
network is late or fails, the bot plays the first legal choice and says so.
With --no-network, or when there is no run, every move is the first legal choice.
--private-run also takes a run that learned on real teams: only from a folder
below private-data/ of this checkout (by default the newest in private-data/runs),
and not in an agent's session. There --team and --run-dir may not lead into any
private-data/ either.

Each battle, finished or not, is stored as one JSON record (the bot's own
channel and decisions) in --out, default private-data/a2 (mode 0700, files
0600). A battle that finished cleanly is also stored as the bot's own Episode
(<room>-<time>.episode.json). A sparring Episode is always private, so it goes
to private-data/a2, whatever --out says. The bot cannot see the human's team,
so every record is private (a class is proven from team hashes, never given):
an --out inside the checkout is refused. A record of a battle that ended in an
Open Team Sheets failure (ots_failure), a forfeited decline, or a fatal error
may hold the human's accepted team sheet, so it is only ever written under
private-data/, whatever --out says.`;

/** A Showdown battle room id; the only shape of `record.room` that may go into a file name. */
const BATTLE_ROOM = /^battle-[a-z0-9-]+$/;

/** Who plays the sparring bot's side without a network: the shared actor rule (ADR-005 §1). */
export const SPARRING_POLICY_ID = ACTOR_RULE_POLICY_ID;

/** The log entries that hold a choice of the bot. */
const SHOWS_A_CHOICE: ReadonlySet<SessionLog["event"]> = new Set(["decision", "sentchoice", "resent_choice", "refusal"]);

/** How much later than the session the policy step gives up. */
const STEP_GRACE_MS = 100;

const DIR_MODE = 0o700;
const FILE_MODE = 0o600;

/** Whether `path` is `dir` or below it (both resolved, no symlinks followed). */
const within = (dir: string, path: string): boolean => {
  const from = relative(resolve(dir), resolve(path));
  return from === "" || (!from.startsWith("..") && !isAbsolute(from));
};

/** JSON for the operator's log: an Error is written as its message. */
const json = (value: unknown): string =>
  JSON.stringify(value, (_key, v: unknown) => (v instanceof Error ? `${v.name}: ${v.message}` : v));

/** What went wrong, for the person at the terminal: the message alone. */
const plain = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/** What the person has to know of a log entry, in plain words; undefined for the rest. */
const forThePerson = (entry: SessionLog): string | undefined => {
  if (entry.event === "challenge_rejected" && entry.reason === "format")
    return "The bot refused a challenge: it plays single battles with closed team sheets only. Choose the format named above and untick Best-of-3.";
  if (entry.event === "challenge_rejected" && entry.reason === "challenger") return "The bot refused a challenge from another name: it plays only against the name given above. Choose that name in the client.";
  if (entry.event === "ots_failure" && entry.reason === "showteam") return `${entry.room}: the team sheets were opened, so the bot gave the battle up: it plays with closed team sheets only.`;
  return undefined;
};

/** How the network did in one battle, for the person at the terminal. */
const networkSummary = (record: A2BattleRecord): string => {
  const own = record.decisions.filter((decision) => decision.policy?.outcome === "answered").length;
  const rest = record.decisions.length - own;
  return `${record.room}: ${record.result} for the bot. The network made ${own} of its ${record.decisions.length} choices${rest === 0 ? "." : `; the other ${rest} were the first legal choice.`}`;
};

/**
 * What the operator's log shows of an entry. A dropped line is raw server
 * text, so only its kind (a leading `|` and the text up to the next `|`) is
 * shown; a line without a leading `|` shows nothing of itself.
 */
const operatorLog = (entry: SessionLog): unknown =>
  entry.event === "dropped" ? { event: "dropped", room: entry.room, kind: /^\|[^|]*/.exec(entry.line)?.[0] ?? "|?" } : entry;

/**
 * The A2 sparring session (ADR-005 §4): launch the pinned server from a
 * runtime copy, run `runA2Bot` on it until a signal, then stop the server.
 * SIGINT and SIGTERM stop the bot and then the server, so Ctrl-C leaves no
 * server running (the launcher's own exit hook fires only on a normal exit).
 * Exit codes: 0 stopped, 1 failed, 2 usage.
 */
export async function runCli(argv: string[], deps: CliDeps): Promise<number> {
  let values;
  try {
    ({ values } = parseArgs({
      args: argv,
      options: {
        challenger: { type: "string" },
        team: { type: "string" },
        format: { type: "string" },
        port: { type: "string", default: "8000" },
        "runtime-root": { type: "string" },
        out: { type: "string" },
        "run-dir": { type: "string" },
        generation: { type: "string" },
        member: { type: "string" },
        likeliest: { type: "boolean", default: false },
        "private-run": { type: "boolean", default: false },
        "no-network": { type: "boolean", default: false },
      },
      strict: true,
    }));
  } catch (error) {
    deps.stderr(`${(error as Error).message}\n${USAGE}`);
    return 2;
  }
  const { port: portText, "private-run": privateRun, "no-network": noNetwork } = values;
  const challenger = values.challenger ?? DEFAULT_NAME;
  // A2 plays closed-sheet formats only (decideChallenge refuses an open one), so the default is the active regulation's format when the snapshot has it, else the only closed format.
  const formats = Object.entries(deps.snapshot.formats).filter(([, spec]) => teamSheetsOf(spec) === "closed").map(([id]) => id);
  const format = values.format ?? (formats.includes(ACTIVE_FORMAT) ? ACTIVE_FORMAT : formats.length === 1 ? formats[0] : undefined);
  const port = Number(portText);
  const out = values.out ?? deps.defaultOutDir;
  const { generation: generationText, member } = values;
  const teamPath = values.team ?? (format === ACTIVE_FORMAT ? deps.defaultTeam : undefined);
  const agentAsksPrivate = privateRun && deps.agentSession;
  const runDir = values["run-dir"] ?? (noNetwork || agentAsksPrivate || format === undefined ? undefined : deps.newestRun(format, privateRun));
  const asksForNetwork = values["run-dir"] !== undefined || generationText !== undefined || member !== undefined || values.likeliest || privateRun;
  /** The rule a path breaks in an agent's session, before anything of it is read. */
  const notForAgents = ((): string | undefined => {
    try {
      assertOwnPaths({ team: values.team, "run-dir": runDir }, !deps.agentSession);
      assertOwnRun("run-dir", runDir, !deps.agentSession);
      return undefined;
    } catch (error) {
      return plain(error);
    }
  })();
  const problem =
    !Number.isInteger(port) || port < 1 || port > 65535
        ? `--port must be an integer from 1 to 65535, not ${portText}`
        : agentAsksPrivate
          ? "--private-run is refused in an agent session: start it yourself in a terminal"
        : notForAgents !== undefined
          ? notForAgents
        : noNetwork && asksForNetwork
          ? "--no-network goes with no option that chooses a network"
        : runDir === undefined && asksForNetwork
          ? `there is no trained run in ${privateRun ? "private-data/runs" : ".tmp/runs"}: name its folder with --run-dir`
        : generationText !== undefined && !/^\d{1,6}$/.test(generationText)
          ? `--generation must be a whole number, not ${generationText}`
        : format === undefined
          ? `--format is required: the rules snapshot has ${formats.length} closed-sheet formats`
          : teamSheetsOf(deps.snapshot.formats[format] ?? {}) === "open"
            ? `--format ${format} is an open-sheet format: the bot client has no confirmready path and plays closed-sheet formats only`
            : within(deps.repoRoot, out) && !within(deps.privateDataDir, out)
              ? `--out ${out} is inside the checkout: records of a private battle go under private-data/ only`
              : teamPath === undefined
                ? `--team is required for --format ${format}`
              : undefined;
  if (problem !== undefined) {
    deps.stderr(`${problem}\n${USAGE}`);
    return 2;
  }

  const controller = new AbortController();
  const asked = deps.menu?.(format as string);
  const menu = asked === undefined ? undefined : { ...asked, engine: deps.engine, snapshot: deps.snapshot, format: format as string, print: (line: string) => deps.stdout(line) };
  const off = deps.onSignal((signal) => {
    deps.stderr(`${signal}: stopping the bot and the server`);
    controller.abort();
  });
  const stored = { rooms: new Set<string>(), failed: false };
  /** What the Episode writer needs, known once the team is read and the server is up. */
  let episodeBase: Omit<A2EpisodeOptions, "collection" | "team"> | undefined;
  let sessionId = "";
  const episodes: Promise<void>[] = [];
  /**
   * The bot's own Episode of a battle that finished cleanly (ADR-009 slice f):
   * a sparring battle against a human, so private whatever the bot's team is,
   * and stored under private-data/ only. A battle that cannot be an Episode
   * (unfinished, a fatal end, a rejoin...) is reported and skipped: its record
   * is stored all the same. A write failure fails the run.
   */
  const storeEpisode = async (record: A2BattleRecord, team: PokemonSet[]): Promise<void> => {
    try {
      const base = episodeBase as NonNullable<typeof episodeBase>;
      const episode = await a2Episode(record, { ...base, team: stampTeam(structuredClone(team) as Parameters<typeof stampTeam>[0], new Set()), collection: { kind: "sparring", session_id: sessionId } });
      deps.makeDir(deps.defaultOutDir, DIR_MODE);
      deps.writeFile(
        join(deps.defaultOutDir, `${record.room}-${deps.now()}.episode.json`),
        `${JSON.stringify(episode, null, 2)}\n`,
        FILE_MODE,
      );
    } catch (error) {
      // A2EpisodeError messages are fixed text. The reader's quote the channel (a player's name), so only its kind is shown.
      if (error instanceof A2EpisodeError) {
        warn(`${record.room}: no Episode: ${error.message}`);
        return;
      }
      if (error instanceof EpisodeError) {
        warn(`${record.room}: no Episode: the battle did not pass the Episode reader`);
        return;
      }
      stored.failed = true;
      warn(`episode ${record.room} not stored: ${json(error instanceof Error ? error : String(error))}`);
    }
  };
  /**
   * Stores one record, once per room. The room id is checked before it goes
   * into a path. A record with an `ots_failure`, an `ots` of `forfeited` or a `fatal` may hold the human's accepted
   * team sheet (a `|showteam|` line that came before the failure was
   * noticed), so it is written under `private-data/` only, whatever `--out`
   * says. A record that cannot be stored is reported and fails the run.
   */
  const store = (record: A2BattleRecord, team: PokemonSet[]): void => {
    if (stored.rooms.has(record.room)) return;
    stored.rooms.add(record.room);
    try {
      if (!BATTLE_ROOM.test(record.room)) throw new RangeError(`not a battle room id: ${JSON.stringify(record.room)}`);
      let dir = out;
      // A forfeited decline or a fatal end can leave `ots_failure` null (the `/forfeit` could
      // not be sent, or the run ended first) while a `|showteam|` line is already in the
      // channel, so those route like an `ots_failure`. The line itself is not removed from the
      // record: the channel is kept as received, and the routing rule is the guard.
      const sheet = record.ots_failure !== null || record.ots === "forfeited" || record.fatal !== null;
      if (sheet && !within(deps.privateDataDir, out)) {
        dir = deps.defaultOutDir;
        warn(`${record.room}: record goes to ${dir}, not ${out}: it may hold the opponent's team sheet`);
      }
      deps.makeDir(dir, DIR_MODE);
      deps.writeFile(join(dir, `${record.room}-${deps.now()}.json`), `${JSON.stringify(record, null, 2)}\n`, FILE_MODE);
    } catch (error) {
      stored.failed = true;
      warn(`record ${record.room} not stored: ${json(error instanceof Error ? error : String(error))}`);
      return;
    }
    if (step !== undefined) warn(networkSummary(record));
    episodes.push(storeEpisode(record, team));
  };
  /** Lines that came while a question was open: the person reads the question first. */
  let held: (() => void)[] | undefined;
  const say = (line: string): void => void (held === undefined ? deps.stdout(line) : held.push(() => deps.stdout(line)));
  const warn = (line: string): void => void (held === undefined ? deps.stderr(line) : held.push(() => deps.stderr(line)));
  const asking = async <T>(menu: () => Promise<T>): Promise<T> => {
    held = [];
    try {
      return await menu();
    } finally {
      const late = held;
      held = undefined;
      for (const print of late) print();
    }
  };
  let server: LocalServer | undefined;
  let changing: Promise<void> | undefined;
  /** Whether the person can still change the bot's team. */
  let changeable = true;
  let step: OpenedPolicyStep | undefined;
  try {
    const refuse = (team: PokemonSet[]): string | undefined => {
      const unknown = runDir === undefined ? [] : unknownPokemon(deps.engine, format as string, team);
      return unknown.length === 0 ? undefined : `the network does not know ${unknown.join(", ")}: give the bot a team without it`;
    };
    if (menu !== undefined) controller.signal.addEventListener("abort", () => menu.input.close(), { once: true });
    const chosen = menu === undefined || values.team !== undefined ? { team: readTeam(deps, format as string, teamPath as string), label: values.team === undefined ? "a made-up team" : `your file ${basename(values.team)}` } : await chooseBotTeam({ ...menu, refuse });
    if (chosen === undefined) return 0;
    const refused = refuse(chosen.team);
    if (refused !== undefined) throw new Error(refused);
    const state: { now: BotTeam } = { now: chosen };
    let policy: SessionPolicy | undefined;
    if (runDir === undefined && !noNetwork) deps.stderr("No trained network was found in .tmp/runs, so the bot plays the first legal choice every time. Name a run's folder with --run-dir.");
    const sampling = values.likeliest ? "argmax" : "sample";
    const session_key = deps.sessionKey();
    if (runDir !== undefined) {
      deps.stderr(`Loading the network of ${privateRun ? "the private run" : `the run ${basename(runDir)}`} (this can take a minute)...`);
      step = await deps.openPolicy({
        engine: deps.engine,
        snapshot: deps.snapshot,
        format: format as string,
        runDir,
        ...(generationText === undefined ? {} : { generation: Number(generationText) }),
        ...(member === undefined ? {} : { member }),
        sampling,
        session_key,
        ...(values["private-run"] ? { private_root: deps.privateDataDir } : {}),
      });
      policy = policyOf(step);
    }
    // No synthetic proof is needed: a sparring Episode is private, and an unproven team is `private`.
    episodeBase = {
      known_synthetic: new Set(),
      manifest: resolveFormat(deps.engine, format as string, deps.snapshot).manifest,
      timer_rules: timerRulesOf(deps.engine, format as string, SERVER_TIMER_TICK),
      behaviour_policy_id: step?.policy_id ?? SPARRING_POLICY_ID,
    };
    const root = values["runtime-root"];
    const copy = deps.createRuntimeCopy(root === undefined ? {} : { runtimeRoot: root });
    server = await deps.launch({ dir: copy.dir, port });
    const name = `Areneon-bot-${server.session.bot_name_suffix}`;
    sessionId = `a2-${server.session.bot_name_suffix}`;
    const url = `ws://127.0.0.1:${port}/showdown/websocket`;
    // `localhost`, never 127.0.0.1: the server's page sends only that name on to a secure (https) client page, and a browser that
    // guards the local network lets no other page ask for the connection.
    const client = `http://localhost:${port}`;
    const formatName = deps.engine.sim.Dex.formats.get(format as string).name;
    deps.stdout(`Open ${client} in your browser, take the name ${challenger}, and challenge ${name} to ${formatName}, not to the entry that ends in (Bo3). Ctrl-C stops everything.`);
    deps.stdout(
      json({
        event: "ready",
        client,
        url,
        bot: name,
        challenger,
        format,
        server_pid: server.session.pid,
        policy_id: step?.policy_id ?? SPARRING_POLICY_ID,
        ...(step === undefined ? {} : { generation: step.generation, sampling, session_key }),
      }),
    );
    if (menu !== undefined) {
      deps.stdout(teamStatus(state.now));
      // What broke may hold a team's text, so it is not shown.
      changing = changeTeamOnRequest({ ...menu, refuse }, state, asking).catch(() => warn("The bot's team can no longer be changed: the menu met an unexpected error. The bot keeps the team it has.")).finally(() => {
        changeable = false;
      });
    }
    const result = await deps.runBot({
      engine: deps.engine,
      snapshot: deps.snapshot,
      url,
      name,
      challenger: challenger,
      format: format as string,
      team: () => state.now.team,
      ...(policy === undefined ? {} : { policy }),
      mode: "live_match",
      signal: controller.signal,
      onLog: (entry: SessionLog) => {
        // The person at the terminal plays against the bot, so what it chose is not shown: the battle's record has it.
        if (menu === undefined || !SHOWS_A_CHOICE.has(entry.event)) say(json(operatorLog(entry)));
        const told = forThePerson(entry);
        if (told !== undefined) warn(told);
      },
      onBattle: (record, team) => {
        store(record, team);
        // The team is read when the line is shown: the person may be choosing another one now.
        const status = (): void => deps.stdout(teamStatus(state.now, changeable));
        if (menu !== undefined) void (held === undefined ? status() : held.push(status));
      },
    });
    // Battles that did not end (a stop) or whose `onBattle` did not run are stored now.
    for (const record of result.battles) store(record, state.now.team);
    await Promise.all(episodes);
    deps.stdout(json({ event: "stopped", battles: result.battles.length }));
    return stored.failed ? 1 : 0;
  } catch (error) {
    deps.stderr(`a2-bot failed: ${plain(error)}`);
    return 1;
  } finally {
    off();
    menu?.input.close();
    await changing;
    await Promise.allSettled(episodes);
    await step?.close();
    await server?.stop();
  }
}

/** The bot's team from its file, as the format plays it. Refused here, before anything starts, if the format does not allow it. */
function readTeam(deps: CliDeps, format: string, path: string): PokemonSet[] {
  let text: string;
  try {
    text = deps.readFile(path);
  } catch (error) {
    throw new Error(`cannot read the team file ${path}: ${plain(error)}`, { cause: error });
  }
  const team = importPaste(deps.engine, text);
  // The validator edits the team in place: a level the file leaves out becomes the format's, an empty name the species'.
  const verdict = validateTeam(deps.engine, resolveFormat(deps.engine, format, deps.snapshot), team);
  if (!verdict.valid) throw new Error(`the team in ${path} is not allowed in ${format}: ${verdict.problems.join("; ")}`);
  return team;
}

/**
 * The policy step as the session's policy. The session cuts a late decision off itself, at the exact budget and with its own record;
 * the step's own limit comes a moment later and only frees what is left.
 */
export function policyOf(step: Pick<OpenedPolicyStep, "policy_id" | "decide">): SessionPolicy {
  return {
    policy_id: step.policy_id,
    decide: ({ room, channel, own_choices, team, budget_ms }) => step.decide({ battle: room, channel, team, own_choices, budget_ms: budget_ms + STEP_GRACE_MS }),
  };
}
