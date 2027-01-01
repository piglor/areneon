// `play-generation --session`: one process plays many generations. A generation played late in a session, after others with other
// checkpoints, is the generation a fresh process plays for the same checkpoints and plan, byte for byte; the team pool is read once;
// a refused request, a failed generation, an `end` and the flags that do not fit a session end it as documented. The stand-in policy
// worker states the checkpoints it is started with.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { engineDataHash, engineDataPath, readEngineDataAny } from "../src/engine-data.ts";
import { type GenerationRequest, type NativeRunSetup, openGenerationRun, runGenerationCli, ServiceLifetimeError, UsageError } from "../src/generation-cli.ts";
import { GENERATION_SESSION_FORMAT, parseSessionLine, runSession, type SessionRound, SessionRequestError } from "../src/generation-session.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { trainingTeamPool } from "../src/league-generation.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { SERVED_WEIGHTS_FILE, servedWeights } from "../src/served-weights.ts";
import { writeCheckpoint } from "./checkpoint-store.ts";
import { activeFormatSample } from "../src/active-sample.ts";

const FAKE = fileURLToPath(new URL("./fake-policy-worker.ts", import.meta.url));
const SHARD = fileURLToPath(new URL("./session-shard-script.ts", import.meta.url));
const HANGS = fileURLToPath(new URL("./close-hangs-script.ts", import.meta.url));
const SIGNAL = fileURLToPath(new URL("./session-signal-script.ts", import.meta.url));
const ORPHAN = fileURLToPath(new URL("./session-orphan-script.ts", import.meta.url));
const DATA = engineDataPath(GOLDEN_FORMAT);

let dir: string;
let A: string;
let B: string;
let config: string;
let worker: string;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "areneon-session-"));
  A = writeCheckpoint(dir, "A");
  B = writeCheckpoint(dir, "B");
  const raw = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown>; seeds: Record<string, unknown> };
  raw.seeds.run_key = "session-test";
  raw.generation.games = 4;
  raw.generation.baseline_games = [];
  raw.generation.max_turns = 4;
  config = join(dir, "config.json");
  writeFileSync(config, JSON.stringify(raw));
  // The worker states the checkpoints it was started with (`--preview`, `--battle`), as the real one does.
  worker = join(dir, "worker.sh");
  const data = engineDataHash(readEngineDataAny(JSON.parse(readFileSync(DATA, "utf8"))));
  writeFileSync(worker, `#!/bin/sh\nwhile [ $# -gt 0 ]; do case "$1" in --preview) P=$2;; --battle) B=$2;; esac; shift; done\nFAKE_CHECKPOINTS="[{\\"role\\":\\"battle\\",\\"checkpoint_id\\":\\"$B\\"},{\\"role\\":\\"preview\\",\\"checkpoint_id\\":\\"$P\\"}]" FAKE_ENGINE_DATA_HASH=${data} exec ${process.execPath} ${FAKE} ok\n`);
  chmodSync(worker, 0o755);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const policy = `policy:${"a".repeat(64)}`;
const common = (): string[] => ["--config", config, "--run-dir", dir, "--engine-data", DATA, "--encoder-version", "fake-1", "--worker-python", worker];
const request = (generation: number, preview: string, battle: string, out: string, extra: Record<string, unknown> = {}): string => JSON.stringify({ kind: "generation", generation, preview, battle, policy_id: policy, out, ...extra });
const oneShot = (generation: number, preview: string, battle: string, out: string): string[] => [...common(), "--generation", String(generation), "--preview", preview, "--battle", battle, "--policy-id", policy, "--out", out];
const digestOf = (found: ReturnType<typeof trainingTeamPool>): string => createHash("sha256").update(JSON.stringify({ hashes: found.hashes, teams: found.teams })).digest("hex");
/** The pool source, counting its loads and keeping the pool it made with its digest from before any generation played. */
const pool = (counter: { n: number; pool?: ReturnType<typeof trainingTeamPool>; before?: string }) => (engine: Parameters<typeof trainingTeamPool>[0], c: { generation: { excluded_abilities: readonly string[] } }) => {
  counter.n++;
  counter.pool = trainingTeamPool(engine, c.generation.excluded_abilities);
  counter.before = digestOf(counter.pool);
  return counter.pool;
};
async function* lines(...all: string[]): AsyncGenerator<string> {
  for (const line of all) yield line;
}
/** Every file under a directory, relative path to bytes. */
function tree(root: string, prefix = ""): Record<string, string> {
  return Object.fromEntries(readdirSync(join(root, prefix)).flatMap((name) => {
    const relative = prefix === "" ? name : `${prefix}/${name}`;
    return statSync(join(root, relative)).isDirectory() ? Object.entries(tree(root, relative)) : [[relative, readFileSync(join(root, relative), "utf8")]];
  }));
}
const quiet = () => vi.spyOn(console, "error").mockImplementation(() => undefined);

const reloadLine = (generation: number, preview: string, battle: string): string => JSON.stringify({ kind: "reload", generation, preview, battle });

describe("the session's request lines", () => {
  it("reads a generation request and an end request", () => {
    expect(parseSessionLine(request(2, A, B, "o"))).toEqual({ kind: "generation", request: { generation: 2, preview: A, battle: B, policy_id: policy, out: "o" } });
    const native = parseSessionLine(request(2, A, B, "o", { native_state: "s", native_summary: "m", routed_policy_id: "r" }));
    expect(native).toMatchObject({ request: { native_state: "s", native_summary: "m", routed_policy_id: "r" } });
    expect(parseSessionLine('{"kind":"end"}')).toEqual({ kind: "end" });
    expect(parseSessionLine(reloadLine(3, A, B))).toEqual({ kind: "reload", request: { generation: 3, preview: A, battle: B } });
  });

  it("refuses a field the format does not name, a missing or mistyped one, and anything that is not one object", () => {
    const refused = (line: string, rule: RegExp): void => expect(() => parseSessionLine(line)).toThrow(rule);
    refused(request(1, A, B, "o", { extra: 1 }), /no field extra/);
    refused('{"kind":"end","generation":1}', /no field generation/);
    refused('{"kind":"stop"}', /generation, reload or end/);
    refused(JSON.stringify({ kind: "reload", generation: 2, preview: A, battle: B, out: "o" }), /a reload request has no field out/);
    refused(reloadLine(0, A, B), /positive integer/);
    refused(reloadLine(2, "", B), /preview must be a non-empty string/);
    refused("not json", /one JSON object/);
    refused("[1]", /one JSON object/);
    refused("null", /one JSON object/);
    refused(request(0, A, B, "o"), /positive integer/);
    refused(request(1.5, A, B, "o"), /positive integer/);
    refused(JSON.stringify({ kind: "generation", generation: 1, preview: A, battle: B, out: "o" }), /policy_id must be a non-empty string/);
    refused(request(1, A, B, ""), /out must be a non-empty string/);
    refused(request(1, A, B, "o", { native_state: "s" }), /come together/);
    expect(() => parseSessionLine("{")).toThrow(SessionRequestError);
  });
});

describe("the session loop", () => {
  const play = (codes: number[]) => vi.fn((request: GenerationRequest) => Promise.resolve(request.generation > 0 ? (codes.shift() ?? 0) : 0));
  const reqs = (n: number): string[] => Array.from({ length: n }, (_, i) => request(i + 1, A, B, `o${i}`));

  it("plays each request in turn, says when each ended, and ends with the input", async () => {
    const out: string[] = [];
    const stub = play([0, 0]);
    expect(await runSession({ input: lines(...reqs(2)), print: (line) => out.push(line), play: stub })).toBe(0);
    expect(out).toEqual([`{"format":"${GENERATION_SESSION_FORMAT}","kind":"session"}`, '{"code":0,"generation":1,"kind":"generation_end"}', '{"code":0,"generation":2,"kind":"generation_end"}']);
    expect(stub.mock.calls.map(([r]) => r.generation)).toEqual([1, 2]);
  });

  it("ends the session with the code of a generation that failed, and plays no later request", async () => {
    const out: string[] = [];
    const stub = play([0, 3]);
    expect(await runSession({ input: lines(...reqs(3)), print: (line) => out.push(line), play: stub })).toBe(3);
    expect(stub).toHaveBeenCalledTimes(2);
    expect(out.at(-1)).toBe('{"code":3,"generation":2,"kind":"generation_end"}');
  });

  it("refuses a request it cannot read with code 2 before playing it", async () => {
    const error = quiet();
    const stub = play([]);
    try {
      expect(await runSession({ input: lines(reqs(1)[0] as string, '{"kind":"generation"}'), print: () => undefined, play: stub })).toBe(2);
      expect(stub).toHaveBeenCalledTimes(1);
      expect(error.mock.calls.flat().join(" ")).toMatch(/generation must be a positive integer/);
    } finally {
      error.mockRestore();
    }
  });

  it("starts a reload between two generations without waiting for it, and answers nothing", async () => {
    const out: string[] = [];
    const happened: string[] = [];
    const input = lines(reqs(1)[0] as string, reloadLine(2, A, B), reqs(2)[1] as string);
    const code = await runSession({ input, print: (line) => out.push(line), play: (r) => (happened.push(`play ${r.generation}`), Promise.resolve(0)), reload: (r) => void happened.push(`reload ${r.generation}`) });
    expect([code, happened]).toEqual([0, ["play 1", "reload 2", "play 2"]]);
    expect(out.slice(1)).toEqual(['{"code":0,"generation":1,"kind":"generation_end"}', '{"code":0,"generation":2,"kind":"generation_end"}']);
  });

  it("refuses a reload with code 2 when the session has no host for it", async () => {
    const error = quiet();
    try {
      const stub = play([]);
      expect(await runSession({ input: lines(reloadLine(1, A, B), ...reqs(1)), print: () => undefined, play: stub })).toBe(2);
      expect(stub).not.toHaveBeenCalled();
      expect(error.mock.calls.flat().join(" ")).toMatch(/no host to reload/);
    } finally {
      error.mockRestore();
    }
  });

  it("ends at an end request, idle or while a generation plays (which is abandoned with code 1)", async () => {
    const out: string[] = [];
    expect(await runSession({ input: lines(reqs(1)[0] as string, '{"kind":"end"}', reqs(2)[1] as string), print: (line) => out.push(line), play: () => new Promise<number>(() => undefined) })).toBe(0);
    expect(out.at(-1)).toBe('{"code":1,"generation":1,"kind":"generation_end"}');
    const idle: string[] = [];
    const stub = play([]);
    expect(await runSession({ input: lines('{"kind":"end"}', ...reqs(1)), print: (line) => idle.push(line), play: stub })).toBe(0);
    expect(stub).not.toHaveBeenCalled();
    expect(idle).toHaveLength(1);
  });

  it("abandons the generation in play when the input ended because its driver died, and says nothing to nobody", async () => {
    const out: string[] = [];
    let asked = 0;
    // The end of the input can be seen a moment before the driver is: it is looked for until the generation ends.
    const orphaned = (): boolean => ++asked > 2;
    const left: number[] = [];
    expect(await runSession({ input: lines(...reqs(1)), print: (line) => out.push(line), play: () => new Promise<number>(() => undefined), orphaned, leave: (code) => void left.push(code) })).toBe(1);
    expect(left).toEqual([1]); // the process ends there, before anything of the run is closed
    expect(out).toEqual([`{"format":"${GENERATION_SESSION_FORMAT}","kind":"session"}`]);
  });

  it("does not mind when an abandoned generation fails later", async () => {
    for (const last of [[], ['{"kind":"end"}']]) {
      let fail: (error: Error) => void = () => undefined;
      const play = (): Promise<number> => new Promise((_resolve, reject) => (fail = reject));
      const leave = vi.fn();
      expect(await runSession({ input: lines(...reqs(1), ...last), print: () => undefined, play, orphaned: () => true, leave })).toBe(last.length === 0 ? 1 : 0);
      fail(new Error("too late")); // an unhandled rejection would fail this test
      await new Promise((resolve) => setTimeout(resolve, 10));
      expect(leave).toHaveBeenCalledTimes(last.length === 0 ? 1 : 0);
    }
  });

  it("by default asks for its parent process and leaves by ending the process", async () => {
    const parent = process.ppid;
    let playing = false;
    const ppid = vi.spyOn(process, "ppid", "get").mockImplementation(() => (playing ? parent + 1 : parent));
    const exit = vi.spyOn(process, "exit").mockImplementation((() => undefined) as never);
    try {
      const play = (): Promise<number> => ((playing = true), new Promise(() => undefined));
      expect(await runSession({ input: lines(...reqs(1)), print: () => undefined, play })).toBe(1);
      expect(exit.mock.calls).toEqual([[1]]);
      exit.mockClear();
      playing = false; // the parent lives: the generation finishes although the input has ended
      expect(await runSession({ input: lines(...reqs(1)), print: () => undefined, play: () => new Promise((resolve) => setTimeout(() => resolve(0), 250)) })).toBe(0);
      expect(exit).not.toHaveBeenCalled();
    } finally {
      ppid.mockRestore();
      exit.mockRestore();
    }
  });

  describe("with a driver process", () => {
    const start = (env: Record<string, string>) => {
      const own = mkdtempSync(join(dir, "orphan-"));
      const driver = spawn(process.execPath, [ORPHAN, "driver"], { stdio: "ignore", env: { ...process.env, ORPHAN_DIR: own, ...env } });
      const seen = (name: string): string | undefined => {
        try {
          return readFileSync(join(own, name), "utf8");
        } catch {
          return undefined;
        }
      };
      const running = (): boolean => {
        try {
          process.kill(Number(seen("session.pid")), 0);
          return true;
        } catch {
          return false;
        }
      };
      return { driver, seen, running };
    };

    it("stops a session whose driver alone was killed before it writes anything more", async () => {
      const { driver, seen, running } = start({});
      await vi.waitFor(() => expect(seen("written")).toBeDefined(), { timeout: 20_000, interval: 5 });
      driver.kill("SIGKILL");
      await vi.waitFor(() => expect(running()).toBe(false), { timeout: 700, interval: 5 }); // the generation would play for a second
      const written = seen("written");
      await new Promise((resolve) => setTimeout(resolve, 1200));
      expect(seen("written")).toBe(written);
      expect(seen("finished")).toBeUndefined();
    });

    it("lets the generation finish when a driver that lives on closed the input", async () => {
      const { driver, seen, running } = start({ ORPHAN_CLOSE: "1" });
      try {
        await vi.waitFor(() => expect(seen("finished")).toBeDefined(), { timeout: 20_000 });
        await vi.waitFor(() => expect(running()).toBe(false), { timeout: 5_000 });
      } finally {
        driver.kill("SIGKILL");
      }
    });
  });

  it("lets a generation finish when the input ends while it plays, and holds a request sent ahead until its turn", async () => {
    const out: string[] = [];
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => (release = resolve));
    const stub = vi.fn(async (r: GenerationRequest) => {
      if (r.generation === 1) await gate;
      return 0;
    });
    const done = runSession({ input: lines(...reqs(2)), print: (line) => out.push(line), play: stub });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(stub).toHaveBeenCalledTimes(1);
    release();
    expect(await done).toBe(0);
    expect(stub.mock.calls.map(([r]) => r.generation)).toEqual([1, 2]);
  });
});

describe("a session that begins the next generation early", () => {
  const ask = (generation: number): string => request(generation, A, B, `o${generation}`);
  const end = (generation: number, code = 0): string => `{"code":${code},"generation":${generation},"kind":"generation_end"}`;
  /** Generations that the test lets go: `write` says that the games are written, `finish` ends one. */
  const stage = () => {
    const rounds = new Map<number, { round: SessionRound; finish: (code: number) => void; fail: (error: Error) => void }>();
    const play = vi.fn((asked: GenerationRequest, round: SessionRound) => new Promise<number>((finish, fail) => void rounds.set(asked.generation, { round, finish, fail })));
    const of = async (generation: number) => {
      await vi.waitFor(() => expect(rounds.has(generation)).toBe(true));
      return rounds.get(generation) as NonNullable<ReturnType<typeof rounds.get>>;
    };
    return { play, of, begun: () => [...rounds.keys()] };
  };
  /** Input that stays open until the test sends or closes it. */
  const wire = () => {
    const waiting: ((read: IteratorResult<string>) => void)[] = [];
    const sent: IteratorResult<string>[] = [];
    const push = (read: IteratorResult<string>): void => {
      const reader = waiting.shift();
      if (reader === undefined) sent.push(read);
      else reader(read);
    };
    const input: AsyncIterable<string> = { [Symbol.asyncIterator]: () => ({ next: () => new Promise((resolve) => (sent.length > 0 ? resolve(sent.shift() as IteratorResult<string>) : void waiting.push(resolve))) }) };
    return { input, send: (...all: string[]) => all.forEach((value) => push({ done: false, value })), close: () => push({ done: true, value: undefined }) };
  };
  const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 20));

  it("begins it when the games of the one before are written, keeps its lines back until that one has ended, and has two in play at most", async () => {
    const out: string[] = [];
    const { play, of, begun } = stage();
    const { input, send, close } = wire();
    const done = runSession({ input, print: (line) => out.push(line), play, early: true });
    send(ask(1), ask(2), ask(3));
    const one = await of(1);
    await settle();
    expect(begun()).toEqual([1]);
    one.round.written();
    const two = await of(2);
    two.round.print("two a");
    two.round.written();
    one.round.print("one");
    await settle();
    expect(begun()).toEqual([1, 2]); // the third waits for the end of the first
    expect(out.slice(1)).toEqual(["one"]);
    one.finish(0);
    const three = await of(3);
    two.round.print("two b");
    expect(out.slice(1)).toEqual(["one", end(1), "two a", "two b"]);
    three.round.print("three");
    three.finish(0); // it ends first and is heard of last
    await settle();
    two.finish(0);
    close();
    expect(await done).toBe(0);
    expect(out.slice(1)).toEqual(["one", end(1), "two a", "two b", end(2), "three", end(3)]);
  });

  it("without early, and for a generation that does not say when its games are written, the next one waits for its end", async () => {
    for (const early of [false, true]) {
      const { play, of, begun } = stage();
      const { input, send, close } = wire();
      const done = runSession({ input, print: () => undefined, play, early });
      send(ask(1), ask(2));
      const one = await of(1);
      if (!early) one.round.written();
      await settle();
      expect(begun()).toEqual([1]);
      one.finish(0);
      const two = await of(2);
      one.round.written(); // too late to begin anything
      two.finish(0);
      close();
      expect(await done).toBe(0);
      expect(play).toHaveBeenCalledTimes(2);
    }
  });

  it("a generation that fails beside the one before is heard of in its turn; one that fails before it ends the session", async () => {
    const out: string[] = [];
    const both = stage();
    const open = wire();
    const done = runSession({ input: open.input, print: (line) => out.push(line), play: both.play, early: true });
    open.send(ask(1), ask(2));
    (await both.of(1)).round.written();
    (await both.of(2)).finish(1);
    await settle();
    expect(out).toHaveLength(1);
    (await both.of(1)).finish(0);
    expect(await done).toBe(1);
    expect(out.slice(1)).toEqual([end(1), end(2, 1)]);

    const first = stage();
    const other = wire();
    const said: string[] = [];
    const ended = runSession({ input: other.input, print: (line) => said.push(line), play: first.play, early: true });
    other.send(ask(1), ask(2));
    (await first.of(1)).round.written();
    const two = await first.of(2);
    (await first.of(1)).finish(3);
    expect(await ended).toBe(3);
    expect(said.slice(1)).toEqual([end(1, 3)]);
    two.fail(new Error("too late")); // an unhandled rejection would fail this test
    await settle();
  });

  it("hears an end request, a line it cannot read and the death of its driver while two are in play", async () => {
    const playing = async (orphaned = (): boolean => false) => {
      const out: string[] = [];
      const left: number[] = [];
      const { play, of } = stage();
      const open = wire();
      const done = runSession({ input: open.input, print: (line) => out.push(line), play, early: true, orphaned, leave: (code) => void left.push(code) });
      open.send(ask(1), ask(2));
      (await of(1)).round.written();
      await of(2);
      return { out, left, of, open, done };
    };
    const ended = await playing();
    ended.open.send('{"kind":"end"}');
    expect(await ended.done).toBe(0);
    expect(ended.out.slice(1)).toEqual([end(1, 1)]);

    const dead = await playing(() => true);
    dead.open.close();
    expect([await dead.done, dead.left, dead.out.length]).toEqual([1, [1], 1]);

    const error = quiet();
    try {
      const wrong = await playing();
      wrong.open.send("nonsense");
      (await wrong.of(1)).finish(0);
      (await wrong.of(2)).finish(0);
      expect(await wrong.done).toBe(2); // in its turn, as without early
      expect(wrong.out.slice(1)).toEqual([end(1), end(2)]);
    } finally {
      error.mockRestore();
    }
  });
});

describe("play-generation --session", () => {
  it("plays generation k after others, with other checkpoints, as a fresh process plays it: the same files byte for byte, the pool read once", async () => {
    const root = mkdtempSync(join(dir, "persistent-"));
    const plan: [number, string, string][] = [[1, A, B], [2, B, A], [3, A, B]];
    const out = (k: number): string => join(root, `session-g${k}`);
    const counted: Parameters<typeof pool>[0] = { n: 0 };
    const printed: string[] = [];
    expect(await runGenerationCli([...common(), "--session"], (line) => printed.push(line), pool(counted) as never, undefined, undefined, undefined, undefined, undefined, lines(...plan.map(([k, p, b]) => request(k, p, b, out(k)))))).toBe(0);
    expect(counted.n).toBe(1);
    expect(digestOf(counted.pool as NonNullable<typeof counted.pool>)).toBe(counted.before); // three generations did not change the shared pool
    expect(printed.filter((line) => line.includes("generation_end"))).toEqual(plan.map(([k]) => `{"code":0,"generation":${k},"kind":"generation_end"}`));
    expect(printed[0]).toContain(GENERATION_SESSION_FORMAT);
    for (const [k, p, b] of plan.slice(1)) {
      const fresh: string[] = [];
      const alone = join(root, `fresh-g${k}`);
      expect(await runGenerationCli(oneShot(k, p, b, alone), (line) => fresh.push(line), pool({ n: 0 }) as never)).toBe(0);
      expect(tree(out(k)), `generation ${k}`).toEqual(tree(alone));
      expect(Object.keys(tree(alone))).toEqual(expect.arrayContaining(["generation.json", "league-run.json", "plan.json", "stream.jsonl", "training-set.json", SERVED_WEIGHTS_FILE]));
      const own = printed.filter((line) => line.startsWith('{"examples"') && line.includes(`"generation":${k},`));
      expect(own[0]).toBe(fresh[0]);
    }
  }, 1_200_000);

  it("shares the pool file the run wrote once with each generation's further game processes", async () => {
    const root = mkdtempSync(join(dir, "shards-"));
    const counted = { n: 0 };
    const ran = (k: number): string => join(root, `s${k}`);
    // The command makes its scratch under os.tmpdir(), shared with every test running at the same time: scan a temp root of its own.
    const temp = mkdtempSync(join(root, "tmp-"));
    const savedTmp = process.env.TMPDIR;
    process.env.TMPDIR = temp;
    try {
      expect(await runGenerationCli([...common(), "--session", "--game-processes", "2"], () => undefined, pool(counted) as never, SHARD, undefined, undefined, undefined, undefined, lines(request(1, A, B, ran(1)), request(2, B, A, ran(2))))).toBe(0);
      expect(readdirSync(temp)).toEqual([]); // the pool file and the scratch are gone with the run
    } finally {
      if (savedTmp === undefined) delete process.env.TMPDIR;
      else process.env.TMPDIR = savedTmp;
    }
    expect(counted.n).toBe(1); // the further game processes read the file instead of loading the pool
    const alone = join(root, "alone");
    expect(await runGenerationCli(oneShot(2, B, A, alone), () => undefined, pool({ n: 0 }) as never)).toBe(0);
    expect(tree(ran(2))).toEqual(tree(alone));
  }, 1_200_000);

  it("ends with the code of a generation that failed, and with 2 for a request it refuses", async () => {
    const root = mkdtempSync(join(dir, "failing-"));
    const error = quiet();
    try {
      const missing = "f".repeat(64);
      const printed: string[] = [];
      expect(await runGenerationCli([...common(), "--session"], (line) => printed.push(line), pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, undefined, lines(request(1, A, B, join(root, "x")), request(2, missing, B, join(root, "y")), request(3, A, B, join(root, "z"))))).toBe(1);
      expect(printed.at(-1)).toBe('{"code":1,"generation":2,"kind":"generation_end"}');
      expect(readdirSync(root)).not.toContain("z"); // nothing after the failed generation was played
      expect(error.mock.calls.flat().join(" ")).toMatch(/cannot be read from the run directory/);
      expect(await runGenerationCli([...common(), "--session"], () => undefined, pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, undefined, lines('{"kind":"nope"}'))).toBe(2);
    } finally {
      error.mockRestore();
    }
  }, 1_200_000);

  it("ends at an idle end request and at the end of the input", async () => {
    expect(await runGenerationCli([...common(), "--session"], () => undefined, pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, undefined, lines('{"kind":"end"}'))).toBe(0);
    expect(await runGenerationCli([...common(), "--session"], () => undefined, pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, undefined, lines())).toBe(0);
  }, 120_000);

  it("plays a native request with the native runner and writes its served weights", async () => {
    const root = mkdtempSync(join(dir, "native-"));
    const state = join(root, "state.json");
    writeFileSync(state, "{}");
    const seen: string[] = [];
    const runner = (context: { out: string; generation: number }) => (seen.push(`${context.generation}`), Promise.resolve({ training_set_hash: "t".repeat(64), examples: 3, summary: { committed_attempt: 1 } }));
    const printed: string[] = [];
    const extra = { native_state: state, native_summary: join(root, "summary.json"), routed_policy_id: `policy:${"e".repeat(64)}` };
    expect(await runGenerationCli([...common(), "--session"], (line) => printed.push(line), pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, runner as never, lines(request(4, A, B, join(root, "g4"), extra)))).toBe(0);
    expect(seen).toEqual(["4"]);
    expect(JSON.parse(readFileSync(join(root, "summary.json"), "utf8"))).toEqual({ committed_attempt: 1 });
    expect(printed.at(-1)).toBe('{"code":0,"generation":4,"kind":"generation_end"}');
    expect(readFileSync(join(root, "g4", SERVED_WEIGHTS_FILE), "utf8")).toContain("served-weights/1");
  }, 120_000);

  describe("--service-lifetime", () => {
    const digest = (c: string): string => c.repeat(64);
    /** A native runner with a run-lifetime host factory that records what the process asks of it. */
    const kit = (failAt?: number, goneAt?: number) => {
      const log: string[] = [];
      const runner = Object.assign(
        (context: { generation: number; early?: { handle: unknown; cancel(): Promise<void> } }) => (log.push(`play ${context.generation} ${String((context.early?.handle as { tag?: string } | undefined)?.tag)}`), Promise.resolve({ training_set_hash: "t".repeat(64), examples: 1, summary: { committed_attempt: 1 } })),
        {
          start: () => (log.push("start"), undefined),
          run_host: (wave: { workers?: number }, run: { run_dir: string }) => {
            log.push(`open ${String(wave.workers)} ${run.run_dir === dir}`);
            return {
              warm: (first: { preview: string; battle: string }) => void log.push(`warm ${first.preview === A}`),
              begin: (next: { generation: number; preview: string; battle: string }) => {
                log.push(`begin ${next.generation}`);
                if (next.generation === failAt) return Promise.reject(new Error("the service refused the reload"));
                return Promise.resolve({ handle: { tag: `g${next.generation}` }, served: { preview: digest("1"), battle: digest(next.generation === 1 ? "2" : "3") } });
              },
              check: () => {
                log.push("check");
                if (log.includes(`begin ${String(goneAt)}`)) throw new Error("the service ended after its reload");
              },
              close: () => (log.push("close"), Promise.resolve()),
            };
          },
        },
      );
      return { log, runner };
    };
    const play = async (flags: string[], generations: (number | string)[], runner: unknown, script?: string, standing: object = {}) => {
      const root = mkdtempSync(join(dir, "lifetime-"));
      const state = join(root, "state.json");
      writeFileSync(state, JSON.stringify(standing));
      const printed: string[] = [];
      const code = await runGenerationCli([...common(), "--session", "--native-wave", "--native-workers", "3", ...flags], (line) => printed.push(line), pool({ n: 0 }) as never, script, undefined, undefined, undefined, runner as never, lines(...generations.map((g) => typeof g === "string" ? g : request(g, A, B, join(root, `g${g}`), { native_state: state, native_summary: join(root, `s${g}.json`), routed_policy_id: `policy:${"e".repeat(64)}` }))));
      return { code, root, printed };
    };

    it("keeps one host for the whole run by default: warmed, reloaded before each generation, closed at the end, and the served digests are the reloaded ones", async () => {
      const { log, runner } = kit();
      const { code, root } = await play([], [1, 2], runner);
      expect(code).toBe(0);
      expect(log).toEqual(["open 3 true", "warm true", "begin 1", "play 1 g1", "begin 2", "play 2 g2", "close"]);
      expect(readFileSync(join(root, "g1", SERVED_WEIGHTS_FILE), "utf8")).toBe(`{"battle":{"id":"${B}","served_weights_digest":"${digest("2")}"},"format":"served-weights/1","preview":{"id":"${A}","served_weights_digest":"${digest("1")}"}}\n`);
      expect(readFileSync(join(root, "g2", SERVED_WEIGHTS_FILE), "utf8")).toContain(digest("3"));
    }, 120_000);

    it("names the parts of each native generation in the phase log, and a play unit's share is no generation", async () => {
      const log = join(mkdtempSync(join(dir, "phases-")), "phases.jsonl");
      vi.stubEnv("ARENEON_PHASE_LOG", log);
      try {
        const { runner } = kit();
        expect((await play([], [1, 2], runner)).code).toBe(0);
        const phases = readFileSync(log, "utf8").trim().split("\n").map((line) => (JSON.parse(line) as { phase: string }).phase);
        const one = ["setup", "reload", "served_weights", "read_standing", "write_summary", "close_workers", "generation_unnamed", "generation"];
        expect(phases.filter((phase) => phase !== "start" && phase !== "pool_load")).toEqual([...one, ...one]);
        writeFileSync(log, "");
        expect((await play([], [1], runner, undefined, { unit: {} })).code).toBe(0);
        expect(readFileSync(log, "utf8")).not.toContain('"generation"');
      } finally {
        vi.unstubAllEnvs();
      }
    }, 120_000);

    it("writes no generation for a play unit that fails before its task is read", async () => {
      const log = join(mkdtempSync(join(dir, "phases-")), "phases.jsonl");
      vi.stubEnv("ARENEON_PHASE_LOG", log);
      const error = quiet();
      try {
        // The reload of generation 2 fails.
        expect((await play([], [1, 2], kit(2).runner, undefined, { unit: {} })).code).toBe(1);
        const phases = readFileSync(log, "utf8").trim().split("\n").map((line) => (JSON.parse(line) as { phase: string }).phase);
        expect(phases.filter((phase) => phase === "reload")).toHaveLength(2);
        expect(phases.filter((phase) => phase.startsWith("generation"))).toEqual([]);
      } finally {
        error.mockRestore();
        vi.unstubAllEnvs();
      }
    }, 120_000);

    it("starts a service for each generation with --service-lifetime play, as before, and writes no digest", async () => {
      const { log, runner } = kit();
      const { code, root } = await play(["--service-lifetime", "play"], [1, 2], runner);
      expect(code).toBe(0);
      expect(log.filter((line) => line.startsWith("open") || line.startsWith("begin") || line === "close")).toEqual([]);
      expect(log.filter((line) => line === "start")).toHaveLength(2);
      expect(readFileSync(join(root, "g1", SERVED_WEIGHTS_FILE), "utf8")).toBe(`{"battle":{"id":"${B}"},"format":"served-weights/1","preview":{"id":"${A}"}}\n`);
    }, 120_000);

    it("with --next-round-early begins a generation when the games of the one before are written: the same files and lines", async () => {
      const { log, runner } = kit();
      const inner = runner as unknown as (context: object) => Promise<unknown>;
      const early = Object.assign(
        async (context: { generation: number; on_games_written?: () => void }) => {
          const answer = await inner(context);
          context.on_games_written?.();
          if (context.generation === 1) await vi.waitFor(() => expect(log).toContain("checked 2"), { timeout: 20_000 });
          log.push(`checked ${context.generation}`);
          return answer;
        },
        { run_host: (wave: { workers?: number }, run: { run_dir: string; next_round_early?: boolean }) => (log.push(`early ${String(run.next_round_early)}`), runner.run_host(wave, run)) },
      );
      const beside = await play(["--next-round-early"], [1, 2], early);
      expect(beside.code).toBe(0);
      expect(log).toEqual(["early true", "open 3 true", "warm true", "begin 1", "play 1 g1", "begin 2", "play 2 g2", "checked 2", "checked 1", "close"]);
      const plain = await play([], [1, 2], kit().runner);
      expect(beside.printed).toEqual(plain.printed);
      for (const g of ["g1", "g2"]) expect(readFileSync(join(beside.root, g, SERVED_WEIGHTS_FILE), "utf8")).toBe(readFileSync(join(plain.root, g, SERVED_WEIGHTS_FILE), "utf8"));
      for (const flags of [["--service-lifetime", "play"], ["--native-units", "2"]]) await expect(play(["--next-round-early", ...flags], [1], kit().runner, "play.ts")).rejects.toThrow("whose one inference service lives for the run");
    }, 120_000);

    it("ends the session with code 1 and closes the host when a reload fails", async () => {
      const error = quiet();
      try {
        const { log, runner } = kit(2);
        const { code, printed } = await play([], [1, 2, 3], runner);
        expect(code).toBe(1);
        expect(printed.at(-1)).toBe('{"code":1,"generation":2,"kind":"generation_end"}');
        expect(log).toEqual(["open 3 true", "warm true", "begin 1", "play 1 g1", "begin 2", "close"]);
        expect(error.mock.calls.flat().join(" ")).toContain("the service refused the reload");
      } finally {
        error.mockRestore();
      }
    }, 120_000);

    it("reloads ahead of a generation when it is asked to, once, and plays it with that answer: the same files", async () => {
      const { log, runner } = kit();
      const ahead = await play([], [1, reloadLine(2, A, B), 2], runner);
      expect(ahead.code).toBe(0);
      expect(log).toEqual(["open 3 true", "warm true", "begin 1", "play 1 g1", "begin 2", "check", "play 2 g2", "close"]);
      const plain = await play([], [1, 2], kit().runner);
      for (const g of ["g1", "g2"]) expect(readFileSync(join(ahead.root, g, SERVED_WEIGHTS_FILE), "utf8")).toBe(readFileSync(join(plain.root, g, SERVED_WEIGHTS_FILE), "utf8"));
      expect(ahead.printed).toEqual(plain.printed);
    }, 120_000);

    it("does not play a generation before the reload made ahead has passed", async () => {
      const { log, runner } = kit();
      const open = runner.run_host as (...args: unknown[]) => { begin(next: { generation: number }): Promise<unknown> };
      runner.run_host = ((...args: unknown[]) => {
        const host = open(...args);
        const begin = host.begin.bind(host);
        return { ...host, begin: async (next: { generation: number }) => {
          const answer = await begin(next);
          await new Promise((resolve) => setTimeout(resolve, 300));
          log.push(`passed ${next.generation}`);
          return answer;
        } };
      }) as never;
      expect((await play([], [1, reloadLine(2, A, B), 2], runner)).code).toBe(0);
      expect(log.slice(2)).toEqual(["begin 1", "passed 1", "play 1 g1", "begin 2", "passed 2", "check", "play 2 g2", "close"]);
    }, 120_000);

    it("does not play with a host that ended after it had passed the reload made ahead, nor reload one ahead that cannot tell", async () => {
      const error = quiet();
      try {
        const gone = kit(undefined, 2);
        const { code, printed } = await play([], [1, reloadLine(2, A, B), 2, 3], gone.runner);
        expect([code, printed.at(-1)]).toEqual([1, '{"code":1,"generation":2,"kind":"generation_end"}']);
        expect(gone.log).toEqual(["open 3 true", "warm true", "begin 1", "play 1 g1", "begin 2", "check", "close"]);
        expect(error.mock.calls.flat().join(" ")).toContain("the service ended after its reload");
        const mute = kit();
        const open = mute.runner.run_host as (...args: unknown[]) => object;
        mute.runner.run_host = ((...args: unknown[]) => ({ ...open(...args), check: undefined })) as never;
        expect((await play([], [1, reloadLine(2, A, B), 2], mute.runner)).code).toBe(2);
        expect(mute.log).not.toContain("begin 2");
      } finally {
        error.mockRestore();
      }
    }, 240_000);

    it("a reload made ahead that fails is that generation's failure; one for another generation or pair, or a second one, plays nothing", async () => {
      const error = quiet();
      try {
        const failed = kit(2);
        const { code, printed } = await play([], [1, reloadLine(2, A, B), 2, 3], failed.runner);
        expect([code, printed.at(-1)]).toEqual([1, '{"code":1,"generation":2,"kind":"generation_end"}']);
        expect(failed.log).toEqual(["open 3 true", "warm true", "begin 1", "play 1 g1", "begin 2", "close"]);
        expect(error.mock.calls.flat().join(" ")).toContain("the service refused the reload");
        for (const other of [reloadLine(3, A, B), reloadLine(2, B, B), reloadLine(2, A, A)]) {
          const { log, runner } = kit();
          expect((await play([], [1, other, 2], runner)).code, other).not.toBe(0);
          expect(log, other).not.toContain("play 2 g2");
        }
        expect(error.mock.calls.flat().join(" ")).toContain("for another generation or pair");
        const twice = kit();
        expect((await play([], [1, reloadLine(2, A, B), reloadLine(2, A, B), 2], twice.runner)).code).toBe(2);
        expect(twice.log.at(-1)).toBe("close");
        const none = kit();
        expect((await play(["--service-lifetime", "play"], [1, reloadLine(2, A, B), 2], none.runner)).code).toBe(2);
        expect(none.log).not.toContain("begin 2");
      } finally {
        error.mockRestore();
      }
    }, 240_000);

    it("closes the run's host when the process is signalled in a generation, and exits with 128 plus the signal", async () => {
      const signals = { SIGHUP: 1, SIGINT: 2, SIGTERM: 15 } as const;
      for (const [name, number] of Object.entries(signals)) {
        const root = mkdtempSync(join(dir, "signal-"));
        const state = join(root, "state.json");
        writeFileSync(state, "{}");
        const child = spawn(process.execPath, [SIGNAL, ...common(), "--session", "--native-wave", "--native-workers", "2"], { stdio: ["pipe", "ignore", "inherit"], env: { ...process.env, SIGNAL_DIR: root } });
        const exited = new Promise<number | null>((resolve) => child.on("exit", resolve));
        child.stdin.write(`${request(1, A, B, join(root, "g"), { native_state: state, native_summary: join(root, "s.json"), routed_policy_id: `policy:${"e".repeat(64)}` })}\n`);
        await vi.waitFor(() => expect(readdirSync(root)).toContain("begun"), { timeout: 60_000 });
        child.kill(name as NodeJS.Signals);
        expect(await exited, name).toBe(128 + number);
        expect(readdirSync(root).filter((entry) => entry === "scratch" || entry.startsWith("closed"))).toEqual(["closed"]);
      }
    }, 180_000);

    describe("--native-units", () => {
      const units = (flags: string[], script: string | undefined, runner: unknown) =>
        openGenerationRun([...common(), "--session", "--native-wave", "--native-workers", "2", ...flags], { print: () => undefined, poolSource: pool({ n: 0 }) as never, nativeRunner: runner as never, ...(script === undefined ? {} : { shardScript: script }) });

      it("gives the run's host the number of units and the command of one, with the inference service or without", async () => {
        const { runner } = kit();
        const seen: { wave: { units?: number }; run: NativeRunSetup }[] = [];
        const host = runner.run_host;
        runner.run_host = (wave, run) => (seen.push({ wave: wave as { units?: number }, run: run as NativeRunSetup }), host(wave, run));
        expect((await play(["--native-units", "2", "--native-routed", "3", "--native-unit-threads", "30", "--native-threads", "2"], [1], runner, "play.ts")).code).toBe(0);
        expect((await play(["--native-units", "1"], [1], runner)).code).toBe(0);
        expect(seen.map(({ wave }) => wave.units)).toEqual([2, undefined]);
        const { run } = seen[0] as (typeof seen)[number];
        const command = (kind: "native" | "showdown"): string[] => (run.unit_command as NonNullable<NativeRunSetup["unit_command"]>)(kind, 15);
        const [native, showdown] = [command("native"), command("showdown")];
        expect(native.slice(0, 2 + process.execArgv.length)).toEqual([process.execPath, ...process.execArgv, "play.ts"]);
        const flagsOf = (line: string[]): string[] => line.filter((word) => word.startsWith("--") && !process.execArgv.includes(word));
        expect(flagsOf(native)).toEqual(expect.arrayContaining(["--session", "--native-wave", "--native-routed", "--native-threads", "--native-workers", "--run-dir"]));
        expect(native.slice(-2)).toEqual(["--native-unit-threads", "15"]);
        expect(flagsOf(native)).not.toContain("--native-units");
        expect(flagsOf(showdown).filter((flag) => flag.startsWith("--native"))).toEqual([]);
        expect(flagsOf(showdown)).toContain("--session");
        expect(run.worker_python).toBe(native[native.indexOf("--worker-python") + 1]);
      }, 120_000);

      it("is a whole number from 1 to 16, for a session whose inference service lives for the run", async () => {
        const { runner } = kit();
        for (const bad of ["0", "17", "2.5", "two"]) await expect(async () => units(["--native-units", bad], "play.ts", runner), bad).rejects.toThrow("--native-units is a whole number from 1 to 16");
        await expect(async () => units(["--native-units", "2", "--service-lifetime", "play"], "play.ts", runner)).rejects.toThrow("whose service lives for the run");
        await expect(async () => units(["--native-units", "2"], undefined, runner)).rejects.toThrow("whose service lives for the run");
      });
    });

    it("refuses --service-lifetime run without a native wave session with workers and a runner that has a run-lifetime host", async () => {
      const { runner } = kit();
      await expect(runGenerationCli([...common(), "--session", "--native-wave", "--service-lifetime", "run"], () => undefined, pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, runner as never)).rejects.toBeInstanceOf(ServiceLifetimeError);
      await expect(runGenerationCli([...common(), "--session", "--native-wave", "--native-workers", "2", "--service-lifetime", "run"], () => undefined, pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, (() => undefined) as never)).rejects.toBeInstanceOf(ServiceLifetimeError);
    });
  });

  it("refuses a native request with --game-processes 2 before any further game process starts, and reports why", async () => {
    const root = mkdtempSync(join(dir, "native-shards-"));
    const state = join(root, "state.json");
    writeFileSync(state, "{}");
    const stub = join(root, "stub-shard.ts");
    const marker = join(root, "shard-started");
    writeFileSync(stub, `import { writeFileSync } from "node:fs";\nwriteFileSync(${JSON.stringify(marker)}, "started");\nsetTimeout(() => undefined, 60000);\n`);
    const rejected: unknown[] = [];
    const spy = (reason: unknown): number => rejected.push(reason);
    process.on("unhandledRejection", spy);
    const error = quiet();
    try {
      const printed: string[] = [];
      const extra = { native_state: state, native_summary: join(root, "summary.json"), routed_policy_id: `policy:${"e".repeat(64)}` };
      const runner = () => Promise.reject(new Error("the native runner must not run"));
      expect(await runGenerationCli([...common(), "--session", "--game-processes", "2"], (line) => printed.push(line), pool({ n: 0 }) as never, stub, undefined, undefined, undefined, runner as never, lines(request(1, A, B, join(root, "g"), extra)))).toBe(2);
      expect(printed.at(-1)).toBe('{"code":2,"generation":1,"kind":"generation_end"}');
      expect(error.mock.calls.flat().join(" ")).toMatch(/a native generation is played by one game process/);
      await new Promise((resolve) => setTimeout(resolve, 500));
      expect(() => statSync(marker)).toThrow(); // no further game process was started
      expect(rejected).toEqual([]);
    } finally {
      process.off("unhandledRejection", spy);
      error.mockRestore();
    }
  }, 120_000);

  it("refuses a request without native_state while the run's native flags are set, instead of ignoring them", async () => {
    const error = quiet();
    try {
      for (const flag of [["--native-wave"], ["--native-routed", "2", "--native-wave"]]) {
        const printed: string[] = [];
        const root = mkdtempSync(join(dir, "refused-"));
        expect(await runGenerationCli([...common(), "--session", ...flag], (line) => printed.push(line), pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, undefined, lines(request(1, A, B, join(root, "g"))))).toBe(2);
        expect(printed.at(-1)).toBe('{"code":2,"generation":1,"kind":"generation_end"}');
        expect(readdirSync(root)).toEqual([]);
      }
      expect(error.mock.calls.flat().join(" ")).toMatch(/would ignore it/);
    } finally {
      error.mockRestore();
    }
  }, 120_000);

  it("exits when its caller sends end, also while a generation plays (the script ends the process)", async () => {
    const root = mkdtempSync(join(dir, "script-"));
    const child = spawn(process.execPath, [SHARD, ...common(), "--session"], { stdio: ["pipe", "pipe", "inherit"] });
    let stdout = "";
    child.stdout.on("data", (chunk: Buffer) => (stdout += chunk.toString()));
    const exited = new Promise<number | null>((resolve) => child.on("exit", resolve));
    child.stdin.write(`${request(1, A, B, join(root, "g"))}\n{"kind":"end"}\n`);
    expect(await exited).toBe(0);
    expect(stdout.trim().split("\n").at(-1)).toBe('{"code":1,"generation":1,"kind":"generation_end"}');
  }, 120_000);

  it("exits with 128 plus the signal even when closing never ends", async () => {
    const child = spawn(process.execPath, [HANGS], { stdio: ["ignore", "pipe", "inherit"] });
    let out = "";
    child.stdout.on("data", (chunk: Buffer) => (out += chunk.toString()));
    const exited = new Promise<number | null>((resolve) => child.on("exit", resolve));
    await vi.waitFor(() => expect(out).toContain("ready"), { timeout: 30_000 });
    child.kill("SIGTERM");
    expect(await exited).toBe(143);
  }, 60_000);

  it("refuses --service-lifetime run, and the flags that do not fit a session", async () => {
    await expect(runGenerationCli([...common(), "--session", "--service-lifetime", "run"], () => undefined, pool({ n: 0 }) as never)).rejects.toBeInstanceOf(ServiceLifetimeError);
    await expect(runGenerationCli([...common(), "--session", "--service-lifetime", "run"], () => undefined, pool({ n: 0 }) as never)).rejects.toThrow(/run-lifetime host/);
    expect(new ServiceLifetimeError("x")).toBeInstanceOf(UsageError);
    await expect(runGenerationCli([...common(), "--session", "--service-lifetime", "forever"])).rejects.toThrow(/run or play/);
    await expect(runGenerationCli([...common(), "--service-lifetime", "play"])).rejects.toThrow(/is for a --session/);
    await expect(runGenerationCli([...common(), "--session", "--out", "x"])).rejects.toThrow(/--out is not for a --session/);
    await expect(runGenerationCli([...common(), "--session", "--generation", "1"])).rejects.toThrow(/--generation is not for a --session/);
    const population = join(dir, "population.json");
    const { populationConfig } = await import("./population-support.ts");
    writeFileSync(population, JSON.stringify(populationConfig(2, 2)));
    await expect(runGenerationCli(["--config", population, ...common().slice(2), "--session"])).rejects.toThrow(/single-lineage/);
    const run = openGenerationRun([...common(), "--session", "--service-lifetime", "play"], { print: () => undefined, poolSource: pool({ n: 0 }) as never });
    expect(run.session).toBe(true);
    await run.close();
  }, 120_000);
});

describe("served-weights.json", () => {
  it("names the pair a generation was played with, canonically and the same every time", () => {
    const record = servedWeights(dir, A, B);
    expect(record).toEqual({ format: "served-weights/1", preview: { id: A }, battle: { id: B } });
    expect(servedWeights(dir, A, B)).toEqual(record);
  });

  it("names the digests a long-lived service reloaded, and refuses one that is not 64 hex digits", () => {
    const digests = { preview: "1".repeat(64), battle: "2".repeat(64) };
    expect(servedWeights(dir, A, B, digests)).toEqual({ format: "served-weights/1", preview: { id: A, served_weights_digest: digests.preview }, battle: { id: B, served_weights_digest: digests.battle } });
    expect(() => servedWeights(dir, A, B, { ...digests, battle: "short" })).toThrow(/digest is 64 lowercase hex digits/);
  });

  it("is written into every generation, as one canonical line", async () => {
    const root = mkdtempSync(join(dir, "weights-"));
    expect(await runGenerationCli([...common(), "--session"], () => undefined, pool({ n: 0 }) as never, undefined, undefined, undefined, undefined, undefined, lines(request(1, A, B, join(root, "g"))))).toBe(0);
    expect(readFileSync(join(root, "g", SERVED_WEIGHTS_FILE), "utf8")).toBe(`{"battle":{"id":"${B}"},"format":"served-weights/1","preview":{"id":"${A}"}}\n`);
  }, 120_000);

  it("refuses a checkpoint it cannot read, an id that is not 64 hex digits, and bytes that hash to another id", () => {
    expect(() => servedWeights(dir, "f".repeat(64), B)).toThrow(/cannot be read from the run directory: ENOENT/);
    expect(() => servedWeights(dir, "../x", B)).toThrow(/64 lowercase hex digits/);
    const wrong = "c".repeat(64);
    mkdirSync(join(dir, "checkpoints"), { recursive: true });
    writeFileSync(join(dir, "checkpoints", `${wrong}.safetensors`), "other bytes");
    expect(() => servedWeights(dir, wrong, B)).toThrow(/hash to another id/);
  });
});
