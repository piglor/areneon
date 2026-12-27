// The launcher of the play units of one machine: it starts them, gives out the shares of the running attempt, starts a unit again that died and hands the
// finished shares to the gatherer (`share-gather.ts`). It is the `ShareSource` of a run that plays with `--native-units`, and lives as long as the run.
//
// A unit is the run's own play command (`--session`) with its own inference service, device and part of the processors. It is asked for one share at a time
// (`native-unit.ts`), so its service lives on from share to share. For an attempt on Showdown the units are started again without an inference service: a
// host that crashed must not keep the generation from being played.
//
// What a generation's units write lies in `<out>/units`, inside the generation's unfinished directory. A run that is stopped plays the generation again.
import { type ChildProcess, spawn } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type { Standing } from "@areneon/native-engine-bridge";
import { type NativeRunHost, SERVED_WEIGHTS_FILE, type ShareManifest, type ShareOrder } from "@areneon/showdown-bridge";
import type { UnitTask } from "./native-unit.ts";
import type { ShadowReplay } from "./native-share.ts";
import { REFUSED_GAMES } from "./refused-games.ts";
import { type ShareExchange, localExchange } from "./share-exchange.ts";
import type { ShareSource } from "./share-gather.ts";
import { issueShare, ShareStopError } from "./share-issues.ts";

const ENVIRONMENT_FILE = "inference-env.json";

export type UnitKind = ShareOrder["play"]["kind"];
export interface PlayUnitsOptions {
  units: number;
  /** The command of a unit. `writers`: how many finished games it writes at once. */
  command(kind: UnitKind, writers: number): string[];
  /** What each unit sees as CUDA_VISIBLE_DEVICES. */
  devices: readonly string[];
  /** The processors of each unit; undefined: they are not divided. */
  processors?: readonly (readonly number[])[] | undefined;
  /** The interpreter of the policy workers. */
  worker_python: string;
  env?: NodeJS.ProcessEnv;
  /** Test seam: where the units' stderr goes (default: this process's). */
  stderr?: number;
  log?: (line: string) => void;
  /** How long a unit gets to end after it was told to. Default 10000. */
  stop_grace_ms?: number;
}

/** One generation that is to be played by the units. */
export interface UnitsGeneration {
  generation: number;
  out: string;
  pair: ShareOrder["pair"];
  policy_id: string;
  routed_policy_id: string;
  code_commit: string;
  /** What a unit needs of the driver's state beside the standing. */
  state: { last_committed: number; writers?: number | undefined; threads?: number | undefined; audit?: string | undefined };
}
/** How a share was played: for the run's metrics, in no hashed file. */
export interface UnitReport {
  attempt: number;
  share: number;
  unit: number;
  /** How often the share was given out before it was settled. */
  issued: number;
  ms: number;
  /** What the unit's own play reported (its wave's counters). */
  summary: unknown;
}

export interface PlayUnits extends NativeRunHost {
  /** The shares of a generation. `finish` removes what the units left, once the generation is put together. */
  generation(play: UnitsGeneration): ShareSource & { reports: UnitReport[]; finish(): void };
}

/** One unit's process, for requests one after the other. */
class UnitProcess {
  readonly kind: UnitKind;
  readonly #child: ChildProcess;
  readonly #ended: Promise<void>;
  readonly #grace: number;
  #answer: ((code: number | null) => void) | undefined;
  #over = false;

  constructor(kind: UnitKind, command: readonly string[], env: NodeJS.ProcessEnv, stderr: number | "inherit", grace_ms: number) {
    this.kind = kind;
    this.#grace = grace_ms;
    this.#child = spawn(command[0] as string, command.slice(1), { env, stdio: ["pipe", "pipe", stderr] });
    this.#child.stdin?.on("error", () => undefined); // it is gone or going: its end says so
    this.#ended = new Promise((resolve) => {
      const end = (): void => {
        this.#over = true;
        this.#answer?.(null);
        resolve();
      };
      this.#child.once("error", end);
      this.#child.once("exit", end);
    });
    createInterface({ input: this.#child.stdout as NonNullable<ChildProcess["stdout"]> }).on("line", (line) => {
      const said = parsed(line);
      if (said.kind === "generation_end") this.#answer?.(typeof said.code === "number" ? said.code : null);
    });
  }

  get over(): boolean {
    return this.#over;
  }

  /** Sends one request; whether the unit did it. One that did not is ending. */
  async play(request: object): Promise<boolean> {
    if (this.#over) return false;
    const code = await new Promise<number | null>((resolve) => {
      this.#answer = resolve;
      this.#child.stdin?.write(`${JSON.stringify(request)}\n`);
    });
    this.#answer = undefined;
    if (code !== 0) await this.end();
    return code === 0;
  }

  /** Ends the process: it is asked to, then signalled, then killed. */
  async end(): Promise<void> {
    const within = (ms: number): Promise<unknown> => {
      let timer: NodeJS.Timeout | undefined;
      return Promise.race([this.#ended, new Promise((resolve) => (timer = setTimeout(resolve, ms)))]).finally(() => clearTimeout(timer));
    };
    if (this.#over) return;
    this.#child.stdin?.end('{"kind":"end"}\n');
    await within(this.#grace);
    if (this.#over) return;
    this.#child.kill("SIGTERM"); // it ends its inference service first
    await within(this.#grace);
    this.#child.kill("SIGKILL");
    await this.#ended;
  }
}

function parsed(line: string): Record<string, unknown> {
  try {
    const value: unknown = JSON.parse(line);
    return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

export function playUnits(options: PlayUnitsOptions): PlayUnits {
  const { units, env = process.env, log = (line) => void process.stderr.write(`${line}\n`), stop_grace_ms: grace = 10_000 } = options;
  const running: (UnitProcess | undefined)[] = Array.from({ length: units }, () => undefined);
  let closed = false;

  /** The unit's process for this kind of play; another one is started when it has none, or one of the other kind. */
  const processOf = async (unit: number, kind: UnitKind, writers: number): Promise<UnitProcess> => {
    const there = running[unit];
    if (there !== undefined && !there.over && there.kind === kind) return there;
    await there?.end();
    if (closed) throw new ShareStopError("the play units were ended");
    const cpus = options.processors?.[unit];
    const command = [...(cpus === undefined ? [] : ["taskset", "-c", cpus.join(",")]), ...options.command(kind, writers)];
    return (running[unit] = new UnitProcess(kind, command, { ...env, CUDA_VISIBLE_DEVICES: options.devices[unit] as string }, options.stderr ?? "inherit", grace));
  };

  const generation = (play: UnitsGeneration): ReturnType<PlayUnits["generation"]> => {
    const root = join(play.out, "units");
    rmSync(root, { recursive: true, force: true });
    const exchange: ShareExchange = localExchange(join(root, "exchange"));
    const reports: UnitReport[] = [];
    let environment: ShareManifest["environment"] | undefined;
    let standing: Standing | undefined;
    const workOf = (order: ShareOrder, share: number, n: number): string => join(root, "work", `${order.attempt}-${share}-${n}`);

    /** Gives a share out until `done` says it is settled; a unit that ends before that has lost it. */
    const giveOut = async (order: ShareOrder, share: number, unit: number, done: (n: number) => boolean, replay?: readonly number[]): Promise<number> => {
      const started = performance.now();
      // A share that is played again for its shadow is not a lost one.
      for (let reason: "late" | "lost" = replay === undefined ? "lost" : "late"; ; reason = "lost") {
        const issue = await issueShare(exchange.issues, order, share, reason);
        const work = workOf(order, share, issue.n);
        mkdirSync(work, { recursive: true });
        const [native_state, native_summary] = [join(work, "state.json"), join(work, "summary.json")];
        const task: UnitTask = { exchange: join(root, "exchange"), order, share, n: issue.n, standing: standing as Standing, worker_python: options.worker_python, refused_games: join(play.out, REFUSED_GAMES), ...(replay === undefined ? {} : { replay: [...replay] }) };
        writeFileSync(native_state, JSON.stringify({ ...play.state, unit: task }));
        const { preview, battle } = play.pair;
        const child = await processOf(unit, order.play.kind, play.state.writers ?? 2);
        const well = await child.play({ kind: "generation", generation: play.generation, preview, battle, policy_id: play.policy_id, out: work, native_state, native_summary, routed_policy_id: play.routed_policy_id });
        if (done(issue.n)) {
          const summary: unknown = well && existsSync(native_summary) ? JSON.parse(readFileSync(native_summary, "utf8")) : null;
          reports.push({ attempt: order.attempt, share, unit, issued: issue.n + 1, ms: Math.round(performance.now() - started), summary });
          return issue.n;
        }
        if (closed) throw new ShareStopError("the play units were ended");
        log(`play units: unit ${unit} ended without share ${share} of attempt ${order.attempt}: it is given out again`);
      }
    };
    /** Spreads work over the units: each takes the next piece when it is free. The first failure ends it once the pieces in play are done. */
    const spread = async <T>(pieces: readonly T[], work: (piece: T, unit: number) => Promise<void>): Promise<void> => {
      const left = [...pieces];
      const failed: unknown[] = [];
      await Promise.all(
        running.map(async (_process, unit) => {
          for (let piece = left.shift(); piece !== undefined && failed.length === 0; piece = left.shift()) await work(piece, unit).catch((error: unknown) => void failed.push(error));
        }),
      );
      if (failed.length > 0) throw failed[0];
    };

    /** The files that say what the generation was played on: one share's, of the lowest number that has them. The units must have served the same weights. */
    const settleFiles = (order: ShareOrder, copies: ReadonlyMap<number, { manifest: unknown }>): void => {
      if (order.play.kind !== "native") return;
      const played = [...copies.keys()].map((share) => reports.findLast((one) => one.attempt === order.attempt && one.share === share) as UnitReport).map(({ share, issued }) => workOf(order, share, issued - 1));
      const served = new Set(played.map((work) => readFileSync(join(work, SERVED_WEIGHTS_FILE), "utf8")));
      if (served.size > 1) throw new ShareStopError("the play units served different weights");
      for (const name of [ENVIRONMENT_FILE, SERVED_WEIGHTS_FILE]) {
        const from = played.map((work) => join(work, name)).find((path) => existsSync(path));
        if (from !== undefined) copyFileSync(from, join(play.out, name));
      }
    };

    return {
      shares: units,
      pair: play.pair,
      code_commit: play.code_commit,
      reports,
      get environment() {
        if (environment === undefined) throw new ShareStopError("no share is finished yet that could say what the units run on");
        return environment;
      },
      order: (proposed) => Promise.resolve(exchange.order(proposed)),
      async collect(order, now) {
        standing = now;
        const open = Array.from({ length: order.shares }, (_, share) => share).filter((share) => !exchange.settled(order, share));
        await spread(open, async (share, unit) => void (await giveOut(order, share, unit, () => exchange.settled(order, share))));
        const copies = exchange.finished(order);
        const [first] = copies.values();
        if (first !== undefined) ({ environment } = first.manifest as ShareManifest);
        settleFiles(order, copies);
        return copies;
      },
      failures: (of) => Promise.resolve(exchange.failures(of)),
      async replay(order, games) {
        const found: ShadowReplay[] = [];
        const shares = [...new Set(games.map((game) => game % order.shares))];
        await spread(shares, async (share, unit) => {
          const at = (n: number): ShadowReplay[] | undefined => exchange.replays({ generation: order.generation, attempt: order.attempt, share, n });
          // A failure that was not there before is this replay's.
          const failures = (): number => exchange.failures(order.generation).filter((failure) => failure.attempt === order.attempt && failure.share === share).length;
          const before = failures();
          const n = await giveOut(order, share, unit, (issued) => at(issued) !== undefined || failures() > before, games.filter((game) => game % order.shares === share));
          found.push(...(at(n) ?? []));
        });
        return found;
      },
      finish: () => rmSync(root, { recursive: true, force: true }),
    };
  };

  const host: PlayUnits = {
    generation,
    // The units load each generation's weights themselves.
    begin: () => Promise.resolve({ handle: host }),
    async close() {
      closed = true;
      await Promise.all(running.map((unit) => unit?.end()));
    },
  };
  return host;
}
