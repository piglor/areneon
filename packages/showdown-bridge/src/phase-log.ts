// Phase marks of a Node process, the twin of `ml/areneon_ml/phase_log.py`: when `ARENEON_PHASE_LOG` names a file, a phase appends one
// JSON line `{"cpu_ms","phase","process","wall_ms"}` to it (whole milliseconds, durations only, never a clock reading). The M-C window's launcher
// assigns each line to the generation in which it appeared and reports the cold generation's lines with the run. Off when the variable is unset or
// empty: no clock is read and nothing is written, and nothing the process computes depends on it either way. CPU is the whole process's
// (`process.cpuUsage`, every thread). One `appendFileSync` per line keeps the lines of several processes whole; a file that cannot be written loses the
// line, never the process.
import { appendFileSync } from "node:fs";
import { performance } from "node:perf_hooks";

export const PHASE_LOG_ENV = "ARENEON_PHASE_LOG";

const pathOf = (env: NodeJS.ProcessEnv): string | undefined => {
  const value = env[PHASE_LOG_ENV];
  return value === undefined || value === "" ? undefined : value;
};

const cpuMs = (): number => {
  const { user, system } = process.cpuUsage();
  return Math.floor((user + system) / 1000);
};

interface Clocks {
  cpu: number;
  wall: number;
}
const clocks = (): Clocks => ({ cpu: cpuMs(), wall: performance.now() });

/** What the phases of this process have covered so far: a time in which several of them run counts once. */
const covered = { open: new Set<symbol>(), since: { cpu: 0, wall: 0 }, cpu: 0, wall: 0 };

function coveredUntil(now: Clocks): Clocks {
  const running = covered.open.size > 0;
  return { cpu: covered.cpu + (running ? now.cpu - covered.since.cpu : 0), wall: covered.wall + (running ? now.wall - covered.since.wall : 0) };
}

/** Counts the time from here until the call it returns (the first one) as covered by a phase. */
function cover(now: Clocks): (now: Clocks) => void {
  const mine = Symbol("phase");
  if (covered.open.size === 0) covered.since = now;
  covered.open.add(mine);
  return (then) => {
    const until = coveredUntil(then);
    if (covered.open.delete(mine) && covered.open.size === 0) Object.assign(covered, until);
  };
}

/** Append one phase line (nothing when the log is off). */
export function recordPhase(processName: string, phase: string, cpu: number, wall: number, env: NodeJS.ProcessEnv = process.env): void {
  const path = pathOf(env);
  if (path === undefined) return;
  const line = JSON.stringify({ cpu_ms: Math.max(0, Math.floor(cpu)), phase, process: processName, wall_ms: Math.max(0, Math.floor(wall)) });
  try {
    appendFileSync(path, `${line}\n`, { mode: 0o600 });
  } catch {
    // a lost line, never a lost process
  }
}

/** Run `fn` as phase `phase` of `processName` (the line is written even when it throws); exactly `fn()` when the log is off. */
export function phased<T>(processName: string, phase: string, fn: () => T, env: NodeJS.ProcessEnv = process.env): T {
  const end = startPhase(processName, phase, env);
  try {
    return fn();
  } finally {
    end();
  }
}

/**
 * Start phase `phase` of `processName`; the call it returns ends it and writes the line, once. For work that is awaited, where phases may overlap: each line's
 * CPU is then the whole process's while the phase lasted. A no-op when the log is off.
 */
export function startPhase(processName: string, phase: string, env: NodeJS.ProcessEnv = process.env): () => void {
  if (pathOf(env) === undefined) return () => undefined;
  const began = clocks();
  const uncover = cover(began);
  let ended = false;
  return () => {
    if (ended) return;
    ended = true;
    const now = clocks();
    uncover(now);
    recordPhase(processName, phase, now.cpu - began.cpu, now.wall - began.wall, env);
  };
}

/**
 * Start `name`, a stretch of work that phases divide; the call it returns ends it, once, and writes two lines: `<name>_unnamed`, the part of it in which no phase
 * ran, and `name`, all of it. It is no phase itself. A phase that an earlier failure left open counts for nothing in it. A no-op when the log is off.
 */
export function startWhole(processName: string, name: string, env: NodeJS.ProcessEnv = process.env): () => void {
  if (pathOf(env) === undefined) return () => undefined;
  const began = clocks();
  Object.assign(covered, coveredUntil(began));
  covered.open.clear();
  const before = coveredUntil(began);
  let ended = false;
  return () => {
    if (ended) return;
    ended = true;
    const now = clocks();
    const named = coveredUntil(now);
    const whole = { cpu: now.cpu - began.cpu, wall: now.wall - began.wall };
    recordPhase(processName, `${name}_unnamed`, whole.cpu - (named.cpu - before.cpu), whole.wall - (named.wall - before.wall), env);
    recordPhase(processName, name, whole.cpu, whole.wall, env);
  };
}

/** Run the awaited `fn` as phase `phase` of `processName` (the line is written even when it throws). */
export async function phasedAsync<T>(processName: string, phase: string, fn: () => Promise<T>, env: NodeJS.ProcessEnv = process.env): Promise<T> {
  const end = startPhase(processName, phase, env);
  try {
    return await fn();
  } finally {
    end();
  }
}

/** Record the process's own start until now: its CPU so far (start-up, module loading) and the wall time since it started (`performance.now()` counts from then). */
export function recordStarted(processName: string, phase = "start", env: NodeJS.ProcessEnv = process.env): void {
  if (pathOf(env) === undefined) return;
  recordPhase(processName, phase, cpuMs(), performance.now(), env);
}
