// The start-up breakdown of a run of the M-C window: where the cold generation's CPU goes, so a window that misses a cold ceiling says why without a
// profiled rerun. Two views, both diagnostics (no gate reads them):
//
// - By role: at each generation boundary the launcher reads the session tree's CPU per process role (the inference service, the Rust game workers, the
//   play process and so on, told by each process's command line). A process that ended is kept under its own role: the launcher looks at the tree every second (`RoleSampler`) and takes an ended
//   child's last CPU out of the reaped CPU of the process that holds it, so a Python worker never counts under the play process (the total is unchanged).
//   Each role gets its CPU in the cold generation and the median of its CPU in the warm ones; their difference is that role's share of the cold start.
//   The standing server, outside the tree, is the role `standing` (the CPU each generation already adds for it).
// - By phase: every process of the run appends phase lines to the file the launcher names in `ARENEON_PHASE_LOG` (`phase-log.ts` in the bridge,
//   `areneon_ml/phase_log.py`): `{"cpu_ms","phase","process","wall_ms"}`. The launcher reads the lines that appeared during each generation and keeps
//   the cold generation's, summed per process and phase.
//
// Whole milliseconds only, durations only, never a clock reading. A malformed phase line is skipped: the breakdown is a reading, never a reason to void a run.
import { closeSync, fstatSync, openSync, readSync } from "node:fs";
import { type ProcStat, type TreeSource, ticksToMs, treeMembers } from "./procfs.ts";

/** The CPU of one role: in the cold generation, and the median over the warm generations (the lower middle's mean with the upper, rounded down, for an even count). */
export interface RoleCpu {
  role: string;
  cold_cpu_ms: number;
  warm_cpu_ms: number;
}

/** One phase of one process in the cold generation, summed over its lines. */
export interface PhaseCost {
  process: string;
  phase: string;
  cpu_ms: number;
  wall_ms: number;
}

export interface Startup {
  roles: RoleCpu[];
  phases: PhaseCost[];
}

export const STANDING_ROLE = "standing";
const OTHER_ROLE = "other";
/** Each role by a command-line argument its processes carry, first match first. */
export const ROLE_MARKS: readonly (readonly [string, string])[] = [
  ["areneon_ml.native_play.service", "service"],
  ["areneon-wave-worker", "wave_worker"],
  ["areneon_ml.worker", "policy_worker"],
  ["digest_service", "digest"],
  ["battle_server", "battle_server"],
  ["play-generation", "play"],
];

/** The role of a process from its command line; `other` for anything else (or a process whose command line could not be read). */
export function roleOf(argv: readonly string[] | null): string {
  if (argv === null) return OTHER_ROLE;
  return ROLE_MARKS.find(([mark]) => argv.some((arg) => arg.includes(mark)))?.[1] ?? OTHER_ROLE;
}

/** What the role reading needs of /proc: the tree source and each process's command line. */
export interface RoleSource extends TreeSource {
  cmdline(pid: number): string[] | null;
}

/** The CPU of the tree of `root` by role, in ms (each member's own and reaped children's CPU under its role); null when the root is gone. A reaped child is not told apart here: see `RoleSampler`. */
export function treeCpuByRole(source: RoleSource, root: number): Record<string, number> | null {
  const members = treeMembers(source, root);
  if (members.length === 0) return null;
  const roles: Record<string, number> = {};
  for (const member of members) {
    const role = roleOf(source.cmdline(member.pid));
    roles[role] = (roles[role] ?? 0) + cpuOf(member);
  }
  return roles;
}

const cpuOf = (m: ProcStat): number => ticksToMs(m.utime + m.stime + m.cutime + m.cstime);

/** What the sampler remembers of a process the last time it was alive. */
interface Seen {
  key: string;
  pid: number;
  ppid: number;
  role: string;
  own: number;
  reaped: number;
  alive: boolean;
}

/**
 * The tree's CPU by role with the processes that have ended and been reaped still under their own role. A parent's `cutime` and `cstime` hold what its reaped children
 * used, so a plain reading puts a Python worker that exited under the Node process that reaped it. The sampler looks at the tree while it is alive (`observe`, called
 * often, and `read`, at each boundary) and remembers each process's last CPU and role. Once a process is gone its last look is credited to its role and taken out of the
 * reaped CPU of the parent that holds it (never more than the parent reaped, and what a child used after its last look stays with the parent). The total of the roles is
 * therefore the plain reading's total, each tick counted once.
 */
export class RoleSampler {
  private readonly seen = new Map<string, Seen>();
  /** The latest key of each pid, so a parent is found by its pid (a reused pid replaces the earlier process). */
  private readonly latest = new Map<number, string>();

  /** Look at the tree of `root` and remember what is found; false when the root is gone. */
  observe(source: RoleSource, root: number): boolean {
    const members = treeMembers(source, root);
    if (members.length === 0) return false;
    for (const entry of this.seen.values()) entry.alive = false;
    for (const member of members) {
      const key = `${member.pid}:${member.starttime}`;
      const role = this.seen.get(key)?.role ?? roleOf(source.cmdline(member.pid));
      this.seen.set(key, { key, pid: member.pid, ppid: member.ppid, role, own: member.utime + member.stime, reaped: member.cutime + member.cstime, alive: true });
      this.latest.set(member.pid, key);
    }
    return true;
  }

  /** The tree's CPU by role in ms, as `treeCpuByRole` but with the ended children under their own roles; null when the root is gone. */
  read(source: RoleSource, root: number): Record<string, number> | null {
    if (!this.observe(source, root)) return null;
    const children = new Map<string, Seen[]>();
    for (const entry of this.seen.values()) {
      const parent = this.latest.get(entry.ppid);
      if (parent !== undefined && !entry.alive) children.set(parent, [...(children.get(parent) ?? []), entry]);
    }
    const ticks: Record<string, number> = {};
    const add = (role: string, value: number): void => {
      ticks[role] = (ticks[role] ?? 0) + value;
    };
    // `budget` is the reaped CPU the process holds; its ended children take their share of it first, the remainder is its own role's
    const share = (entry: Seen, budget: number): void => {
      let rest = budget;
      for (const child of children.get(entry.key) ?? []) {
        const claim = Math.min(child.own + child.reaped, rest);
        rest -= claim;
        const own = Math.min(child.own, claim);
        add(child.role, own);
        share(child, claim - own);
      }
      add(entry.role, rest);
    };
    for (const entry of this.seen.values()) {
      if (!entry.alive) continue;
      add(entry.role, entry.own);
      share(entry, entry.reaped);
    }
    const roles: Record<string, number> = {};
    for (const [role, value] of Object.entries(ticks)) roles[role] = ticksToMs(value);
    return roles;
  }
}

/** Each role's CPU per generation (cold first) as cold and warm median; roles sorted by name. Empty with no warm generation. */
export function rolesOf(generations: readonly Readonly<Record<string, number>>[]): RoleCpu[] {
  const [cold, ...warm] = generations;
  if (cold === undefined || warm.length === 0) return [];
  const names = [...new Set(generations.flatMap((g) => Object.keys(g)))].sort();
  return names.map((role) => {
    const values = warm.map((g) => g[role] ?? 0).sort((a, b) => a - b);
    const lo = values[(values.length - 1) >> 1] as number;
    const hi = values[values.length >> 1] as number;
    return { role, cold_cpu_ms: cold[role] ?? 0, warm_cpu_ms: Math.floor((lo + hi) / 2) };
  });
}

/** The per-role difference of two readings (`after` less `before`, a role absent from one counting 0). */
export function roleDelta(before: Readonly<Record<string, number>>, after: Readonly<Record<string, number>>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const role of new Set([...Object.keys(before), ...Object.keys(after)])) out[role] = (after[role] ?? 0) - (before[role] ?? 0);
  return out;
}

const isWhole = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const PHASE_KEYS = ["cpu_ms", "phase", "process", "wall_ms"];

/** One phase line, or null when it is not exactly `{"cpu_ms","phase","process","wall_ms"}` with whole numbers and non-empty names. */
export function parsePhaseLine(line: string): PhaseCost | null {
  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    return null;
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const v = value as Record<string, unknown>;
  if (Object.keys(v).sort().join(",") !== PHASE_KEYS.join(",")) return null;
  if (typeof v.process !== "string" || v.process === "" || typeof v.phase !== "string" || v.phase === "" || !isWhole(v.cpu_ms) || !isWhole(v.wall_ms)) return null;
  return { process: v.process, phase: v.phase, cpu_ms: v.cpu_ms, wall_ms: v.wall_ms };
}

/** The phases summed per process and phase, sorted by process then phase. */
export function sumPhases(lines: readonly PhaseCost[]): PhaseCost[] {
  const sums = new Map<string, PhaseCost>();
  for (const line of lines) {
    const key = `${line.process}\u0000${line.phase}`;
    const seen = sums.get(key);
    sums.set(key, seen === undefined ? { ...line } : { ...seen, cpu_ms: seen.cpu_ms + line.cpu_ms, wall_ms: seen.wall_ms + line.wall_ms });
  }
  return [...sums.values()].sort((a, b) => (a.process === b.process ? (a.phase < b.phase ? -1 : 1) : a.process < b.process ? -1 : 1));
}

/** Reads the phase log as it grows: each `take` returns the complete lines written since the last one (a line still being written waits for the next). */
export class PhaseLogReader {
  readonly path: string;
  #offset = 0;
  #partial = "";

  constructor(path: string) {
    this.path = path;
  }

  take(): PhaseCost[] {
    let text = "";
    try {
      const fd = openSync(this.path, "r");
      try {
        const size = fstatSync(fd).size;
        if (size > this.#offset) {
          const buffer = Buffer.alloc(size - this.#offset);
          const read = readSync(fd, buffer, 0, buffer.length, this.#offset);
          this.#offset += read;
          text = buffer.subarray(0, read).toString("utf8");
        }
      } finally {
        closeSync(fd);
      }
    } catch {
      return []; // no line written yet
    }
    const parts = (this.#partial + text).split("\n");
    this.#partial = parts.pop() as string;
    return parts.map(parsePhaseLine).filter((line): line is PhaseCost => line !== null);
  }
}

/** A run record's `startup`, closed: exactly `roles` and `phases`, each entry exactly its fields with whole numbers (a role's CPU may be negative: see the module comment). */
export function readStartup(value: unknown): Startup | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const v = value as Record<string, unknown>;
  if (Object.keys(v).sort().join(",") !== "phases,roles" || !Array.isArray(v.roles) || !Array.isArray(v.phases)) return null;
  const roleOk = (r: unknown): boolean => {
    if (typeof r !== "object" || r === null) return false;
    const e = r as Record<string, unknown>;
    return Object.keys(e).sort().join(",") === "cold_cpu_ms,role,warm_cpu_ms" && typeof e.role === "string" && Number.isSafeInteger(e.cold_cpu_ms) && Number.isSafeInteger(e.warm_cpu_ms);
  };
  const phaseOk = (p: unknown): boolean => typeof p === "object" && p !== null && parsePhaseLine(JSON.stringify(p)) !== null;
  return v.roles.every(roleOk) && v.phases.every(phaseOk) ? (value as Startup) : null;
}

/** The lines of the verdict's journal text for one run's start-up: each role's share of the cold start (cold less warm), largest first, then the cold generation's phases. */
export function renderStartup(runId: string, startup: Startup): string[] {
  const roles = [...startup.roles].sort((a, b) => b.cold_cpu_ms - b.warm_cpu_ms - (a.cold_cpu_ms - a.warm_cpu_ms) || (a.role < b.role ? -1 : 1));
  return [
    `### ${runId}`,
    "",
    "| role | cold CPU ms | warm CPU ms | cold less warm ms |",
    "| --- | --- | --- | --- |",
    ...roles.map((r) => `| ${r.role} | ${r.cold_cpu_ms} | ${r.warm_cpu_ms} | ${r.cold_cpu_ms - r.warm_cpu_ms} |`),
    "",
    "| process | phase | CPU ms | wall ms |",
    "| --- | --- | --- | --- |",
    ...startup.phases.map((p) => `| ${p.process} | ${p.phase} | ${p.cpu_ms} | ${p.wall_ms} |`),
    "",
  ];
}
