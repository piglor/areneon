import { type ChildProcess, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { fileURLToPath } from "node:url";
import type { LaunchOptions, LocalServer, RuntimeCopyOptions } from "@areneon/local-server";
import { ACTIVE_OPEN_FORMAT, loadEngine, loadRulesSnapshot, type PokemonSet } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { type CliDeps, runCli, USAGE } from "../src/cli.ts";
import { madeUpTeams, teamInput } from "../src/team-menu.ts";
import type { A2BattleRecord, A2BotOptions, A2SessionResult, DecisionRecord } from "../src/index.ts";
import { FORMAT, freePort, groupAlive, playRecordedBattle, startLocalServer, TEAM_FIXTURES, tempDir } from "./local-battle.ts";

/** Pokémon the network is taken not to know: every legal one has data today. */
const strangers = vi.hoisted(() => [] as string[]);
vi.mock("../src/policy-step.ts", async (load) => ({
  ...(await load<object>()),
  unknownPokemon: (_engine: unknown, _format: string, team: PokemonSet[]) => team.map((set) => set.species).filter((species) => strangers.includes(species)),
}));

const engine = loadEngine();
const snapshot = loadRulesSnapshot(engine.commit);
const TEAM = join(TEAM_FIXTURES.dir, "legal-synthetic.txt");
const RECORD = { room: "battle-x-1", ots: "idle", ots_failure: null, fatal: null, decisions: [] as DecisionRecord[] } as A2BattleRecord;
/** The team file as many people write one: without its `Level: 50` lines. */
const withoutLevels = (path: string): string => readFileSync(path, "utf8").replace(/^Level: 50 *\n/gm, "");
const REPO = "/repo";
const PRIVATE = "/repo/private-data";

interface Fake {
  deps: CliDeps;
  out: string[];
  err: string[];
  calls: string[];
  bot: A2BotOptions[];
  /** Files written: [path, parsed record, mode], and the directories made. */
  files: [string, A2BattleRecord, number][];
  dirs: [string, number][];
  signal: (name: string) => void;
}

/** runCli on fakes: no server starts and nothing connects. */
function fake(overrides: Partial<CliDeps> = {}): Fake {
  const out: string[] = [];
  const err: string[] = [];
  const calls: string[] = [];
  const bot: A2BotOptions[] = [];
  const files: [string, A2BattleRecord, number][] = [];
  const dirs: [string, number][] = [];
  let handler: (name: string) => void = () => {};
  const server = {
    url: "http://127.0.0.1:8123",
    session: { bot_name_suffix: "abc123", pid: 4242 },
    stop: async () => {
      calls.push("stop");
    },
  } as unknown as LocalServer;
  const deps: CliDeps = {
    engine,
    snapshot,
    readFile: (path) => readFileSync(path, "utf8"),
    createRuntimeCopy: (options: RuntimeCopyOptions) => {
      calls.push(`copy ${options.runtimeRoot ?? "default"}`);
      return { dir: "/copy", commit: engine.commit, distSha256: "0" } as never;
    },
    launch: async (options: LaunchOptions) => {
      calls.push(`launch ${options.dir} ${options.port}`);
      return server;
    },
    runBot: async (options) => {
      bot.push(options);
      options.onLog?.({ event: "logged_in", name: options.name });
      options.onBattle?.(RECORD, teamOf(options));
      return { battles: [RECORD] };
    },
    onSignal(h) {
      handler = h;
      calls.push("trap");
      return () => calls.push("untrap");
    },
    openPolicy: async (options) => {
      calls.push(`network ${options.runDir} ${options.generation ?? "newest"} ${options.member ?? "-"} ${options.sampling} ${options.session_key}`);
      return {
        policy_id: "policy:fake",
        generation: options.generation ?? 7,
        decide: async (input) => ({ choice: `for ${input.battle} within ${input.budget_ms}` }) as never,
        close: async () => void calls.push("network closed"),
      };
    },
    newestRun: () => undefined,
    agentSession: false,
    defaultTeam: TEAM,
    sessionKey: () => "5e55",
    makeDir: (dir, mode) => dirs.push([dir, mode]),
    writeFile: (path, data, mode) => files.push([path, JSON.parse(data) as A2BattleRecord, mode]),
    repoRoot: REPO,
    privateDataDir: PRIVATE,
    defaultOutDir: `${PRIVATE}/a2`,
    now: () => 1234,
    stdout: (line) => out.push(line),
    stderr: (line) => err.push(line),
    ...overrides,
  };
  return { deps, out, err, calls, bot, files, dirs, signal: (name) => handler(name) };
}

/** The team the bot would start its next battle with. */
const teamOf = ({ team }: A2BotOptions): PokemonSet[] => (typeof team === "function" ? team() : team);

describe("runCli (the A2 sparring entry point)", () => {
  it("launches the server, runs the bot as a live match, records its battles, then stops the server", async () => {
    const f = fake();
    const code = await runCli(["--challenger", "Sparring Human", "--no-network", "--team", TEAM, "--port", "8123"], f.deps);
    expect(code).toBe(0);
    expect(f.calls).toEqual(["trap", "copy default", "launch /copy 8123", "untrap", "stop"]);
    const [options] = f.bot as [A2BotOptions];
    expect(options).toMatchObject({
      url: "ws://127.0.0.1:8123/showdown/websocket",
      name: "Areneon-bot-abc123",
      challenger: "Sparring Human",
      format: FORMAT,
      mode: "live_match",
    });
    expect(teamOf(options).map((set) => set.species)).toHaveLength(6);
    // The first line is for a person: where to go, under which name, and whom to challenge. `localhost`, never 127.0.0.1.
    expect(f.out[0]).toBe("Open http://localhost:8123 in your browser, take the name Sparring Human, and challenge Areneon-bot-abc123 to " + engine.sim.Dex.formats.get(FORMAT).name + ", not to the entry that ends in (Bo3). Ctrl-C stops everything.");
    expect(JSON.parse(f.out[1] as string)).toMatchObject({ event: "ready", client: "http://localhost:8123", bot: "Areneon-bot-abc123", server_pid: 4242, policy_id: "actor-rule@a2" });
    expect(options.policy).toBeUndefined();
    expect(JSON.parse(f.out[2] as string)).toEqual({ event: "logged_in", name: "Areneon-bot-abc123" });
    expect(JSON.parse(f.out.at(-1) as string)).toEqual({ event: "stopped", battles: 1 });
    // Stored once, though both onBattle and the result carry it.
    expect(f.files).toEqual([["/repo/private-data/a2/battle-x-1-1234.json", RECORD, 0o600]]);
    expect(f.dirs).toEqual([["/repo/private-data/a2", 0o700]]);
  });

  it("passes the runtime root, record directory, data class and format through", async () => {
    const f = fake();
    const argv = ["--challenger", "h", "--no-network", "--team", TEAM, "--format", FORMAT];
    expect(await runCli([...argv, "--runtime-root", "/rt", "--out", "/out"], f.deps)).toBe(0);
    expect(f.calls).toContain("copy /rt");
    expect(f.calls).toContain("launch /copy 8000");
    // The class is proven from team hashes, never given: nothing to pass.
    expect(f.bot[0]).not.toHaveProperty("data_class");
    expect(f.bot[0]?.known_synthetic).toBeUndefined();
    expect(f.bot[0]?.opponent_team).toBeUndefined();
    expect(f.files[0]?.[0]).toBe("/out/battle-x-1-1234.json");
  });

  it("logs a dropped line by its kind only", async () => {
    const f = fake({
      runBot: async (options) => {
        options.onLog?.({ event: "dropped", room: "battle-x-1", line: "|unknownkind|secret text" });
        options.onLog?.({ event: "dropped", room: "battle-x-1", line: "|bare" });
        options.onLog?.({ event: "dropped", room: "battle-x-1", line: "secret|no leading pipe" });
        return { battles: [] };
      },
    });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(0);
    const dropped = f.out.filter((line) => line.includes('"dropped"'));
    expect(dropped.map((line) => JSON.parse(line))).toEqual([
      { event: "dropped", room: "battle-x-1", kind: "|unknownkind" },
      { event: "dropped", room: "battle-x-1", kind: "|bare" },
      { event: "dropped", room: "battle-x-1", kind: "|?" },
    ]);
    expect(f.out.join("\n")).not.toContain("secret");
  });

  it("also stores the battles the session ends without onBattle (unfinished), once each", async () => {
    const unfinished = { room: "battle-x-2", result: "unfinished", ots: "idle", ots_failure: null, fatal: null } as A2BattleRecord;
    const f = fake({
      runBot: async (options) => {
        options.onBattle?.(RECORD, teamOf(options));
        return { battles: [RECORD, unfinished] };
      },
    });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(0);
    expect(f.files.map(([path]) => path)).toEqual([
      "/repo/private-data/a2/battle-x-1-1234.json",
      "/repo/private-data/a2/battle-x-2-1234.json",
    ]);
  });

  it("refuses a record whose room is not a battle room id, and fails the run", async () => {
    const bad = (room: string) => ({ room, ots: "idle", ots_failure: null, fatal: null }) as A2BattleRecord;
    const f = fake({
      runBot: async () => ({ battles: [bad("../../etc/x"), bad("battle-Up"), bad("lobby"), bad("battle-ok-9")] }),
    });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(1);
    expect(f.files.map(([path]) => path)).toEqual(["/repo/private-data/a2/battle-ok-9-1234.json"]);
    const refusals = f.err.filter((line) => !line.includes("no Episode"));
    expect(refusals).toHaveLength(3);
    expect(refusals[0]).toContain("not a battle room id");
  });

  it("reports a record that cannot be written, and still stops the server", async () => {
    const f = fake({
      writeFile: () => {
        throw "disk full";
      },
    });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(1);
    expect(f.err).toEqual(['record battle-x-1 not stored: "disk full"']);
    expect(f.calls.at(-1)).toBe("stop");
  });

  it("writes an ots_failure record only under private-data, whatever --out says", async () => {
    const failed = { room: "battle-x-3", ots: "forfeited", fatal: null, ots_failure: { reason: "showteam", detail: "|showteam|p2" } } as A2BattleRecord;
    const run = (extra: string[]) => {
      const f = fake({ runBot: async () => ({ battles: [failed] }) });
      return runCli(["--challenger", "h", "--no-network", "--team", TEAM, ...extra], f.deps).then(
        () => f,
      );
    };
    const outside = await run(["--out", "/elsewhere"]);
    expect(outside.files.map(([path]) => path)).toEqual(["/repo/private-data/a2/battle-x-3-1234.json"]);
    expect(outside.err[0]).toContain("may hold the opponent's team sheet");
    const inside = await run(["--out", "/repo/private-data/other"]);
    expect(inside.files.map(([path]) => path)).toEqual(["/repo/private-data/other/battle-x-3-1234.json"]);
    expect(inside.err.filter((line) => !line.includes("no Episode"))).toEqual([]);
  });

  it.each([
    ["an ots_failure", { ots: "forfeited", ots_failure: { reason: "refused", detail: "x" }, fatal: null }],
    ["a forfeited decline whose failure was not recorded", { ots: "forfeited", ots_failure: null, fatal: null }],
    ["a fatal error", { ots: "idle", ots_failure: null, fatal: { error: "SessionError", channel_complete: true } }],
  ])("writes the record of %s under private-data only", async (_name, fields) => {
    const record = { room: "battle-x-7", ...fields } as A2BattleRecord;
    const f = fake({ runBot: async () => ({ battles: [record] }) });
    await runCli(["--challenger", "h", "--no-network", "--team", TEAM, "--out", "/elsewhere"], f.deps);
    expect(f.files.map(([path]) => path)).toEqual(["/repo/private-data/a2/battle-x-7-1234.json"]);
    expect(f.err[0]).toContain("may hold the opponent's team sheet");
  });

  it("refuses an --out inside the checkout unless it is under private-data (every record is private)", async () => {
    const argv = ["--challenger", "h", "--no-network", "--team", TEAM];
    for (const out of ["/repo/records", "/repo", "/repo/private-data/../records"]) {
      const f = fake();
      expect(await runCli([...argv, "--out", out], f.deps)).toBe(2);
      expect(f.err[0]).toContain("is inside the checkout");
      expect(f.calls).toEqual([]);
    }
    const priv = fake();
    expect(await runCli([...argv, "--out", "/repo/private-data/x"], priv.deps)).toBe(0);
    const outside = fake();
    expect(await runCli([...argv, "--out", "/srv/records"], outside.deps)).toBe(0);
  });

  it("aborts the bot on a signal and still stops the server", async () => {
    let aborted: AbortSignal | undefined;
    const f = fake({
      runBot: (options) =>
        new Promise<A2SessionResult>((done) => {
          aborted = options.signal;
          options.signal?.addEventListener("abort", () => done({ battles: [] }));
        }),
    });
    const running = runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps);
    await expect.poll(() => aborted).toBeDefined();
    f.signal("SIGINT");
    expect(await running).toBe(0);
    expect(aborted?.aborted).toBe(true);
    expect(f.err).toEqual(["SIGINT: stopping the bot and the server"]);
    expect(f.calls.slice(-2)).toEqual(["untrap", "stop"]);
  });

  it("stops the server when the bot fails, and reports the failure", async () => {
    const f = fake({ runBot: () => Promise.reject(new RangeError("boom")) });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(1);
    expect(f.err).toEqual(["a2-bot failed: boom"]);
    expect(f.calls.slice(-2)).toEqual(["untrap", "stop"]);
  });

  it("stores the records of the battles a fatal error ended, then exits 1 and stops the server", async () => {
    const unfinished = { room: "battle-x-5", result: "unfinished", ots: "idle", ots_failure: null, fatal: { error: "RefusalError" } };
    const failed = { room: "battle-x-6", ots: "forfeited", fatal: null, ots_failure: { reason: "showteam", detail: "|showteam|p2" } } as A2BattleRecord;
    const f = fake({
      runBot: (options) => {
        options.onBattle?.(unfinished as unknown as A2BattleRecord, teamOf(options));
        options.onBattle?.(failed, teamOf(options));
        return Promise.reject(new RangeError("boom"));
      },
    });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM, "--out", "/srv/records"], f.deps)).toBe(1);
    expect(f.files.map(([path]) => path)).toEqual([
      "/repo/private-data/a2/battle-x-5-1234.json",
      "/repo/private-data/a2/battle-x-6-1234.json",
    ]);
    expect(f.files[0]?.[2]).toBe(0o600);
    expect(f.err.at(-1)).toBe("a2-bot failed: boom");
    expect(f.calls.slice(-2)).toEqual(["untrap", "stop"]);
  });

  it("starts no server when the team is unreadable", async () => {
    const f = fake({
      readFile: () => {
        throw "unreadable";
      },
    });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", "nope"], f.deps)).toBe(1);
    expect(f.err).toEqual(["a2-bot failed: cannot read the team file nope: unreadable"]);
    expect(f.calls).toEqual(["trap", "untrap"]);
  });

  it.each([
    [["--challenger", "h", "--no-network", "--team", TEAM, "--data-class", "synthetic"], "Unknown option '--data-class'"],
    [["--challenger", "h", "--no-network", "--team", TEAM, "--port", "0"], "--port must be an integer from 1 to 65535"],
    [["--challenger", "h", "--no-network", "--team", TEAM, "--port", "x"], "--port must be an integer"],
    [["--challenger", "h", "--bogus"], "Unknown option '--bogus'"],
  ])("refuses %j as usage", async (argv, message) => {
    const f = fake();
    expect(await runCli(argv, f.deps)).toBe(2);
    expect(f.err[0]).toContain(message);
    expect(f.err[0]).toContain(USAGE);
    expect(f.calls).toEqual([]);
  });

  it("defaults to the active regulation's format when the snapshot holds it beside another", async () => {
    const two = { ...snapshot, formats: { ...snapshot.formats, other: snapshot.formats[FORMAT] } } as typeof snapshot;
    const f = fake({ snapshot: two });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(0);
  });

  it("needs --format when the rules snapshot has more than one and none is the active one", async () => {
    const spec = snapshot.formats[FORMAT];
    const two = { ...snapshot, formats: { other: spec, another: spec } } as typeof snapshot;
    const f = fake({ snapshot: two });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(2);
    expect(f.err[0]).toContain("--format is required: the rules snapshot has 2 closed-sheet formats");
  });

  it("refuses the open-sheet Bo3 format as usage (no confirmready path)", async () => {
    const f = fake();
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM, "--format", ACTIVE_OPEN_FORMAT], f.deps)).toBe(2);
    expect(f.err[0]).toContain("is an open-sheet format");
    expect(f.calls).toEqual([]);
  });
});

const SCRIPT = fileURLToPath(new URL("../scripts/a2-bot.ts", import.meta.url));

/** Every stdout JSON line of `child`, as it comes. */
function events(child: ChildProcess): Record<string, unknown>[] {
  const seen: Record<string, unknown>[] = [];
  let buffer = "";
  child.stdout?.on("data", (chunk: Buffer) => {
    buffer += chunk.toString("utf8");
    const lines = buffer.split("\n");
    buffer = lines.pop() as string;
    // The first line is text for a person; every other one is an event.
    for (const line of lines.filter((l) => l.startsWith("{"))) seen.push(JSON.parse(line) as Record<string, unknown>);
  });
  return seen;
}

describe("the a2-bot process", () => {
  it.each(["SIGINT", "SIGTERM"] as const)(
    "stops the bot and the server on %s, leaving no server process",
    async (signal) => {
      const runtime = tempDir("cli-runtime");
      const out = tempDir("cli-out");
      const child = spawn(
        process.execPath,
        [SCRIPT, "--no-network", "--challenger", "Nobody Here", "--team", TEAM].concat(
          ["--port", String(await freePort()), "--runtime-root", runtime.dir, "--out", out.dir],
        ),
        { stdio: ["ignore", "pipe", "pipe"] },
      );
      const seen = events(child);
      const exited = new Promise<number | null>((done) => child.once("exit", (code) => done(code)));
      try {
        const find = (event: string) => seen.find((entry) => entry.event === event);
        await expect.poll(() => find("logged_in"), { timeout: 30_000 }).toBeDefined();
        const pid = find("ready")?.server_pid as number;
        expect(groupAlive(pid)).toBe(true);
        child.kill(signal);
        expect(await exited).toBe(0);
        expect(groupAlive(pid)).toBe(false);
      } finally {
        child.kill("SIGKILL");
        runtime.remove();
        out.remove();
      }
    },
    60_000,
  );
});

describe("runCli at a terminal: the menu of the bot's team", () => {
  /** A person who types `lines`; what is typed later goes through `type`. */
  const person = (...lines: string[]) => {
    const keys = new PassThrough();
    const type = (line: string) => void keys.write(`${line}\n`);
    lines.forEach(type);
    const menu: CliDeps["menu"] = (format) => ({ input: teamInput(keys), madeUp: madeUpTeams(engine, format) });
    return { menu, type, keys };
  };
  const ARGS = ["--challenger", "h", "--no-network"];

  it("asks for the team, says which one the bot has, and takes another between battles", async () => {
    const { menu, type } = person("2");
    const seen: string[][] = [];
    const f = fake({
      menu,
      runBot: async (options) => {
        const names = () => void seen.push(teamOf(options).map((set) => set.species));
        names();
        options.onLog?.({ event: "decision", room: "battle-x-1", decision: {} as never });
        type("t");
        await vi.waitFor(() => expect(f.out.filter((line) => line.startsWith("Which team"))).toHaveLength(2));
        // What comes while the question is open waits for the answer.
        options.onLog?.({ event: "battle_started", room: "battle-x-1" });
        options.onLog?.({ event: "challenge_rejected", from: "x", format: "x", reason: "challenger", detail: "x" });
        expect(f.out.at(-1)).toContain("keep made up: Tyranitar");
        options.onBattle?.(RECORD, teamOf(options));
        type("1");
        await vi.waitFor(() => expect(f.out.some((line) => line.includes("It counts from the next battle"))).toBe(true));
        names();
        return { battles: [RECORD] };
      },
    });
    expect(await runCli(ARGS, f.deps)).toBe(0);
    expect(seen.map(([first]) => first)).toEqual(["Tyranitar", "Venusaur"]);
    expect(f.out.some((line) => line.startsWith("The bot's team: made up: Tyranitar"))).toBe(true);
    // The bot's choices stay out of the terminal of the person it plays against.
    expect(f.out.some((line) => line.includes('"decision"'))).toBe(false);
    expect(f.out.at(-2)).toBe("The bot's team: made up: Venusaur, Charizard, Blastoise, Pikachu, Snorlax, Gengar. To change it, type t and press Enter.");
    const asked = f.out.findIndex((line) => line.includes("It counts from the next battle"));
    expect(f.out.findIndex((line) => line.includes("battle_started"))).toBeGreaterThan(asked);
    expect(f.err).toContain("The bot refused a challenge from another name: it plays only against the name given above. Choose that name in the client.");
  });

  it("does not ask when --team names one, but takes another later", async () => {
    const { menu } = person();
    const f = fake({ menu });
    expect(await runCli([...ARGS, "--team", TEAM], f.deps)).toBe(0);
    expect(f.out.some((line) => line.startsWith("Which team"))).toBe(false);
    expect(f.out.some((line) => line.startsWith("The bot's team: your file "))).toBe(true);
  });

  it("goes on with the team it has, and shuts down as always, when the menu breaks between battles", async () => {
    let asked = 0;
    const input = { ...teamInput(new PassThrough()), next: async () => { asked += 1; throw new Error("a secret team"); } };
    const broke = "The bot's team can no longer be changed: the menu met an unexpected error. The bot keeps the team it has.";
    const f = fake({
      menu: () => ({ input, madeUp: madeUpTeams(engine, FORMAT) }),
      runBot: async (options) => {
        await vi.waitFor(() => expect(f.err).toContain(broke));
        options.onBattle?.(RECORD, teamOf(options));
        return { battles: [RECORD] };
      },
    });
    expect(await runCli([...ARGS, "--team", TEAM], f.deps)).toBe(0);
    expect(asked).toBe(1);
    expect([...f.err, ...f.out].join()).not.toContain("a secret team");
    // The line after a battle no longer offers what the menu cannot do.
    const status = f.out.filter((line) => line.startsWith("The bot's team: "));
    expect(status[0]).toContain("To change it, type t");
    expect(status.at(-1)).toBe("The bot's team: your file legal-synthetic.txt.");
    expect(f.calls.slice(-2)).toEqual(["untrap", "stop"]);
  });

  it("no longer offers another team once the terminal's input has ended", async () => {
    const { menu, keys } = person();
    const f = fake({
      menu,
      runBot: async (options) => {
        keys.end();
        await vi.waitFor(() => {
          options.onBattle?.(RECORD, teamOf(options));
          expect(f.out.at(-1)).toBe("The bot's team: your file legal-synthetic.txt.");
        });
        return { battles: [RECORD] };
      },
    });
    expect(await runCli([...ARGS, "--team", TEAM], f.deps)).toBe(0);
  });

  it("starts nothing when the person leaves the question", async () => {
    const { menu, keys } = person();
    keys.end();
    const ended = fake({ menu });
    expect(await runCli(ARGS, ended.deps)).toBe(0);
    expect(ended.calls).toEqual(["trap", "untrap"]);
    const stopped = fake({ menu: person().menu });
    const code = runCli(ARGS, stopped.deps);
    await vi.waitFor(() => expect(stopped.out.length).toBeGreaterThan(0));
    stopped.signal("SIGINT");
    expect(await code).toBe(0);
    expect(stopped.calls).toEqual(["trap", "untrap"]);
  });

  it("asks again for a team with a Pokémon the network does not know, and refuses one that --team names", async () => {
    strangers.push("Venusaur");
    try {
      const f = fake({ menu: person("1", "2").menu });
      expect(await runCli(["--run-dir", "/run"], f.deps)).toBe(0);
      expect(f.out).toContain("  - the network does not know Venusaur: give the bot a team without it");
      expect(teamOf(f.bot[0] as A2BotOptions)[0]?.species).toBe("Tyranitar");
      const named = fake();
      expect(await runCli(["--run-dir", "/run", "--team", TEAM], named.deps)).toBe(1);
      expect(named.err).toContain("a2-bot failed: the network does not know Venusaur: give the bot a team without it");
      expect(named.calls).toEqual(["trap", "untrap"]);
    } finally {
      strangers.length = 0;
    }
  });
});

describe("runCli with a trained network", () => {
  const ARGS = ["--challenger", "h", "--team", TEAM, "--run-dir", "/run"];

  it("loads the newest network before the server starts, plays it and closes it", async () => {
    const f = fake();
    expect(await runCli(ARGS, f.deps)).toBe(0);
    expect(f.calls).toEqual(["trap", "network /run newest - sample 5e55", "copy default", "launch /copy 8000", "untrap", "network closed", "stop"]);
    expect(JSON.parse(f.out[1] as string)).toMatchObject({ policy_id: "policy:fake", generation: 7, sampling: "sample", session_key: "5e55" });
    const policy = f.bot[0]?.policy;
    expect(policy?.policy_id).toBe("policy:fake");
    // The session's own limit comes first: the step gets a moment more.
    expect(await policy?.decide({ room: "battle-x-1", budget_ms: 1_000 } as never)).toEqual({ choice: "for battle-x-1 within 1100" });
  });

  it("gives the bot and the network the team as the format plays it, whatever levels the file leaves out", async () => {
    const teams: PokemonSet[][] = [];
    const f = fake({
      readFile: withoutLevels,
      openPolicy: async () => ({ policy_id: "policy:fake", generation: 7, decide: async ({ team }: { team: PokemonSet[] }) => (teams.push(team), { choice: "x" }), close: async () => undefined }) as never,
    });
    expect(await runCli(ARGS, f.deps)).toBe(0);
    const given = teamOf(f.bot[0] as A2BotOptions);
    await f.bot[0]?.policy?.decide({ room: "battle-x-1", team: given, budget_ms: 1_000 } as never);
    for (const team of [given, teams[0]]) {
      expect(team?.map((set) => set.level)).toEqual([50, 50, 50, 50, 50, 50]);
      expect(team?.every((set) => set.name !== "")).toBe(true);
    }
  });

  it("needs no option: the newest trained network, a synthetic team and the name Areneon-human", async () => {
    const looked: unknown[] = [];
    const f = fake({ newestRun: (...asked) => (looked.push(asked), "/repo/.tmp/runs/newest") });
    expect(await runCli([], f.deps)).toBe(0);
    expect(looked).toEqual([[FORMAT, false]]);
    expect(f.calls[1]).toBe("network /repo/.tmp/runs/newest newest - sample 5e55");
    expect(f.err[0]).toBe("Loading the network of the run newest (this can take a minute)...");
    expect(f.bot[0]).toMatchObject({ challenger: "Areneon-human", format: FORMAT });
    expect(teamOf(f.bot[0] as A2BotOptions)).toHaveLength(6);
    expect(f.out[0]).toContain("take the name Areneon-human");
  });

  it("looks for a private run only with --private-run, and does not name it", async () => {
    const f = fake({ newestRun: (_format, privateRun) => (privateRun ? "/repo/private-data/runs/mine" : undefined) });
    expect(await runCli(["--private-run"], f.deps)).toBe(0);
    expect(f.calls[1]).toContain("network /repo/private-data/runs/mine");
    expect(f.err[0]).toBe("Loading the network of the private run (this can take a minute)...");
  });

  it("refuses a private run in an agent's session before it looks for one", async () => {
    for (const argv of [["--private-run"], ["--private-run", "--run-dir", "/run"]]) {
      const f = fake({ agentSession: true, newestRun: () => { throw new Error("looked"); } });
      expect(await runCli(argv, f.deps)).toBe(2);
      expect(f.err[0]).toContain("--private-run is refused in an agent session");
      expect(f.calls).toEqual([]);
    }
  });

  it("reads no team and no run below private-data/ in an agent's session, and names the option only", async () => {
    const readFile = (): string => { throw new Error("read"); };
    const secret = "/x/private-data/bot-teams/secret.txt";
    for (const [option, argv] of [["team", ["--no-network", "--team", secret]], ["run-dir", ["--run-dir", "/x/private-data/runs/secret"]]] as const) {
      const f = fake({ agentSession: true, readFile });
      expect(await runCli([...argv], f.deps)).toBe(2);
      expect(f.err[0]).toContain(`--${option} leads into private-data/, which is for your own terminal only`);
      expect(f.err.join()).not.toContain("secret");
      expect(f.calls).toEqual([]);
    }
    const found = fake({ agentSession: true, newestRun: () => "/x/private-data/runs/secret" });
    expect(await runCli([], found.deps)).toBe(2);
    expect(found.calls).toEqual([]);
    const folder = mkdtempSync(join(tmpdir(), "own-run-"));
    try {
      writeFileSync(join(folder, "run-config.json"), "{}");
      symlinkSync("/x/private-data/secret", join(folder, "games"));
      const linked = fake({ agentSession: true });
      expect(await runCli(["--run-dir", folder], linked.deps)).toBe(2);
      expect(linked.err[0]).toContain("--run-dir holds something that leads into private-data/");
      expect(linked.err.join()).not.toContain("secret");
      expect(linked.calls).toEqual([]);
    } finally {
      rmSync(folder, { recursive: true, force: true });
    }
    const own = fake({ readFile: () => readFileSync(TEAM, "utf8") });
    expect(await runCli(["--no-network", "--team", secret], own.deps)).toBe(0);
  });

  it("plays without a network when told to, and says so when it found none", async () => {
    const told = fake({ newestRun: () => "/repo/.tmp/runs/newest" });
    expect(await runCli(["--no-network"], told.deps)).toBe(0);
    expect(told.bot[0]?.policy).toBeUndefined();
    expect(told.err.filter((line) => line.includes("network"))).toEqual([]);
    const none = fake();
    expect(await runCli([], none.deps)).toBe(0);
    expect(none.err.filter((line) => line.includes("network"))).toEqual(["No trained network was found in .tmp/runs, so the bot plays the first legal choice every time. Name a run's folder with --run-dir."]);
  });

  it("needs a team for a format that is not the active one", async () => {
    const spec = snapshot.formats[FORMAT];
    const f = fake({ snapshot: { ...snapshot, formats: { other: spec } } as typeof snapshot });
    expect(await runCli([], f.deps)).toBe(2);
    expect(f.err[0]).toContain("--team is required for --format other");
  });

  it("takes a generation, a member and the likeliest move", async () => {
    const f = fake();
    expect(await runCli([...ARGS, "--generation", "12", "--member", "m1", "--likeliest"], f.deps)).toBe(0);
    expect(f.calls[1]).toBe("network /run 12 m1 argmax 5e55");
  });

  it("says in plain words why it refused a Best-of-3 and why it gave a battle with open sheets up", async () => {
    const f = fake({
      runBot: async ({ onLog }) => {
        const from = { event: "challenge_rejected", from: "h", format: "x" } as const;
        onLog?.({ ...from, reason: "format", detail: "x is an open-sheet format the bot client does not play" });
        onLog?.({ ...from, reason: "challenger", detail: "x" });
        onLog?.({ event: "ots_failure", room: "battle-x-1", reason: "showteam", detail: "|showteam|p2" });
        onLog?.({ event: "ots_failure", room: "battle-x-2", reason: "refused", detail: "x" });
        return { battles: [] };
      },
    });
    expect(await runCli(["--challenger", "h", "--no-network", "--team", TEAM], f.deps)).toBe(0);
    expect(f.err).toEqual([
      "The bot refused a challenge: it plays single battles with closed team sheets only. Choose the format named above and untick Best-of-3.",
      "The bot refused a challenge from another name: it plays only against the name given above. Choose that name in the client.",
      "battle-x-1: the team sheets were opened, so the bot gave the battle up: it plays with closed team sheets only.",
    ]);
  });

  it("lets a private run in only with --private-run, and only from private-data; its records go where they always go", async () => {
    const asked: Parameters<CliDeps["openPolicy"]>[0][] = [];
    for (const extra of [[], ["--private-run"]]) {
      const f = fake();
      const open = f.deps.openPolicy;
      expect(await runCli([...ARGS, ...extra], { ...f.deps, openPolicy: (options) => (asked.push(options), open(options)) })).toBe(0);
      expect(f.files.map(([path, , mode]) => [path, mode])).toEqual([[`${PRIVATE}/a2/battle-x-1-1234.json`, 0o600]]);
      expect(f.dirs[0]).toEqual([`${PRIVATE}/a2`, 0o700]);
    }
    expect(asked[0]).not.toHaveProperty("private_root");
    expect(asked[1]?.private_root).toBe(PRIVATE);
  });

  it("says after each battle how many choices were the network's", async () => {
    const played = (...outcomes: string[]) => ({ ...RECORD, result: "win", decisions: outcomes.map((outcome) => ({ policy: { policy_id: "p", outcome } })) }) as unknown as A2BattleRecord;
    const of = async (record: A2BattleRecord) => {
      const f = fake({ runBot: async (options) => (options.onBattle?.(record, teamOf(options)), { battles: [record] }) });
      await runCli(ARGS, f.deps);
      return f.err.find((line) => line.includes("for the bot"));
    };
    expect(await of(played("answered", "late", "answered"))).toBe("battle-x-1: win for the bot. The network made 2 of its 3 choices; the other 1 were the first legal choice.");
    expect(await of(played("answered"))).toBe("battle-x-1: win for the bot. The network made 1 of its 1 choices.");
  });

  it("starts nothing when the network cannot be loaded, or does not know a Pokémon of the team", async () => {
    const broken = fake({ openPolicy: async () => { throw new Error("no finished generation yet"); } });
    expect(await runCli(ARGS, broken.deps)).toBe(1);
    expect(broken.err.at(-1)).toBe("a2-bot failed: no finished generation yet");
    expect(broken.calls).toEqual(["trap", "untrap"]);
  });

  it.each([
    [["--generation", "3"], "there is no trained run in .tmp/runs: name its folder with --run-dir"],
    [["--private-run"], "there is no trained run in private-data/runs: name its folder with --run-dir"],
    [["--no-network", "--likeliest"], "--no-network goes with no option that chooses a network"],
    [[...ARGS, "--generation", "last"], "--generation must be a whole number, not last"],
  ])("refuses %j", async (argv, message) => {
    const f = fake();
    expect(await runCli(argv, f.deps)).toBe(2);
    expect(f.err[0]).toContain(message);
  });

  it("refuses a team the format does not allow before anything starts", async () => {
    const f = fake();
    const path = join(TEAM_FIXTURES.dir, "illegal-item-clause.txt");
    expect(await runCli(["--challenger", "h", "--no-network", "--team", path], f.deps)).toBe(1);
    expect(f.err[0]).toContain(`the team in ${path} is not allowed in ${FORMAT}: `);
    expect(f.calls).toEqual(["trap", "untrap"]);
  });
});

describe("runCli: the bot's own Episode (ADR-009 slice f)", () => {
  let local: Awaited<ReturnType<typeof startLocalServer>>;
  let real: A2BattleRecord;
  beforeAll(async () => {
    local = await startLocalServer();
    ({ mine: real } = await playRecordedBattle(local));
  }, 90_000);
  afterAll(async () => {
    await local?.stop();
  });

  const run = (record: A2BattleRecord, overrides: Partial<CliDeps> = {}, extra: string[] = []) => {
    const f = fake({ runBot: async (options) => (options.onBattle?.(record, teamOf(options)), { battles: [record] }), ...overrides });
    return runCli(["--challenger", "h", "--no-network", "--team", TEAM, ...extra], f.deps).then((code) => ({ f, code }));
  };

  it("stores a finished battle as a private sparring Episode beside its record, under private-data only", async () => {
    const { f, code } = await run(real, {}, ["--out", "/elsewhere"]);
    expect(code).toBe(0);
    expect(f.err).toEqual([]);
    const [record, episode] = f.files;
    expect(record?.[0]).toBe(`/elsewhere/${real.room}-1234.json`);
    expect(episode?.[0]).toBe(`/repo/private-data/a2/${real.room}-1234.episode.json`);
    expect(episode?.[2]).toBe(0o600);
    expect(f.dirs).toContainEqual(["/repo/private-data/a2", 0o700]);
    expect(episode?.[1]).toMatchObject({
      data_class: "private",
      rights: "owner-private",
      player: real.player,
      provenance: {
        runtime: "A2",
        behaviour_policy_id: "actor-rule@a2",
        collection: { kind: "sparring", session_id: "a2-abc123" },
      },
    });
    expect(Object.keys(episode?.[1] ?? {}).sort()).toEqual(
      ["channel", "data_class", "decisions", "player", "provenance", "result", "rights", "schema_version", "team"],
    );
  });

  it("stores the team as the format plays it when the file leaves the levels out", async () => {
    const { f, code } = await run(real, { readFile: withoutLevels });
    expect(code).toBe(0);
    const episode = f.files[1]?.[1] as unknown as { team: { team: PokemonSet[] } };
    expect(episode.team.team.map((set) => set.level)).toEqual([50, 50, 50, 50, 50, 50]);
  });

  it("reports a battle that cannot be an Episode and goes on: its record is stored all the same", async () => {
    const { f, code } = await run({ ...real, defect: true });
    expect(code).toBe(0);
    expect(f.files.map(([path]) => path)).toEqual([`/repo/private-data/a2/${real.room}-1234.json`]);
    expect(f.err).toEqual([`${real.room}: no Episode: the battle had a defect: the engine refused a non-pending candidate`]);
  });

  it("shows only the kind of a reader refusal, never what it quotes", async () => {
    const { f, code } = await run({ ...real, result: real.result === "win" ? "loss" : "win" });
    expect(code).toBe(0);
    expect(f.err).toEqual([`${real.room}: no Episode: the battle did not pass the Episode reader`]);
  });

  it("fails the run when the Episode cannot be written", async () => {
    const { f, code } = await run(real, {
      writeFile: (path) => {
        if (path.endsWith(".episode.json")) throw new Error("disk full");
      },
    });
    expect(code).toBe(1);
    expect(f.err).toEqual([`episode ${real.room} not stored: "Error: disk full"`]);
    const text = await run(real, {
      writeFile: (path) => {
        if (path.endsWith(".episode.json")) throw "no space";
      },
    });
    expect(text.f.err).toEqual([`episode ${real.room} not stored: "no space"`]);
  });
});
