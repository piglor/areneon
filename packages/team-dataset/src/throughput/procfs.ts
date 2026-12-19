// /proc readers of the throughput harness (Linux only): the kernel's text formats parsed into integers, and a reader that takes the
// /proc root as an argument so a test can build a fake tree. Nothing here spawns a process, so reading never adds CPU time to the
// harness's reaped children (the figure the arm's CPU total is taken from).
import { readdirSync, readFileSync, readlinkSync } from "node:fs";
import { join } from "node:path";

/** The kernel counts CPU time in /proc in USER_HZ = 100 ticks a second, whatever its own timer frequency. */
export const TICKS_PER_SECOND = 100;
export const ticksToMs = (ticks: number): number => (ticks * 1000) / TICKS_PER_SECOND;

export class ProcfsError extends Error {
  override name = "ProcfsError";
}

/** The fields of /proc/<pid>/stat the harness uses (times in clock ticks, `rssPages` in pages). */
export interface ProcStat {
  pid: number;
  comm: string;
  state: string;
  ppid: number;
  pgrp: number;
  session: number;
  utime: number;
  stime: number;
  cutime: number;
  cstime: number;
  threads: number;
  starttime: number;
  rssPages: number;
}

const integer = (text: string | undefined): number => {
  if (text === undefined || !/^-?\d+$/.test(text)) throw new ProcfsError("not a /proc stat line");
  return Number(text);
};

/** Parse one /proc/<pid>/stat line. The comm is in parentheses and may hold spaces and parentheses, so the LAST closing parenthesis ends it. */
export function parseStat(text: string): ProcStat {
  const open = text.indexOf(" (");
  const close = text.lastIndexOf(")");
  if (open < 0 || close < open) throw new ProcfsError("not a /proc stat line");
  const rest = text.slice(close + 1).trim().split(/\s+/);
  // rest[0] is field 3 (state), so field n is rest[n - 3].
  if (rest.length < 22) throw new ProcfsError("not a /proc stat line");
  return {
    pid: integer(text.slice(0, open)),
    comm: text.slice(open + 2, close),
    state: rest[0] as string,
    ppid: integer(rest[1]),
    pgrp: integer(rest[2]),
    session: integer(rest[3]),
    utime: integer(rest[11]),
    stime: integer(rest[12]),
    cutime: integer(rest[13]),
    cstime: integer(rest[14]),
    threads: integer(rest[17]),
    starttime: integer(rest[19]),
    rssPages: integer(rest[21]),
  };
}

/** A load average to hundredths from its decimal text, with no floating point. */
function centi(text: string | undefined): number {
  const match = text === undefined ? null : /^(\d+)(?:\.(\d+))?$/.exec(text);
  if (match === null) throw new ProcfsError("not a /proc loadavg line");
  return Number(match[1]) * 100 + Number(((match[2] ?? "") + "00").slice(0, 2));
}

/** The 1 and 5 minute load averages times 100. */
export function parseLoadavg(text: string): { load1Centi: number; load5Centi: number } {
  const [one, five] = text.trim().split(/\s+/);
  return { load1Centi: centi(one), load5Centi: centi(five) };
}

export interface MemInfo {
  totalKib: number;
  availableKib: number;
  swapTotalKib: number;
  swapFreeKib: number;
}

/** MemTotal, MemAvailable, SwapTotal and SwapFree of /proc/meminfo, in KiB. */
export function parseMeminfo(text: string): MemInfo {
  const find = (key: string): number => {
    const match = new RegExp(`^${key}:\\s+(\\d+)\\s*kB`, "m").exec(text);
    if (match === null) throw new ProcfsError(`/proc/meminfo has no ${key}`);
    return Number(match[1]);
  };
  return { totalKib: find("MemTotal"), availableKib: find("MemAvailable"), swapTotalKib: find("SwapTotal"), swapFreeKib: find("SwapFree") };
}

/** The aggregate `cpu` line of /proc/stat: busy is everything but idle and iowait over the eight time fields (user nice system idle iowait irq softirq steal). */
export function parseCpuStat(text: string): { busy: number; total: number } {
  const line = text.split("\n").find((candidate) => /^cpu\s/.test(candidate));
  if (line === undefined) throw new ProcfsError("not a /proc stat file");
  const [user, nice, system, idle, iowait, irq, softirq, steal] = line.trim().split(/\s+/).slice(1, 9).map(Number) as [number, number, number, number, number, number, number, number];
  const total = user + nice + system + idle + iowait + irq + softirq + steal;
  return { busy: total - idle - iowait, total };
}

/** The processor count and the first model name of /proc/cpuinfo. */
export function parseCpuinfo(text: string): { logicalCpus: number; model: string } {
  const logicalCpus = (text.match(/^processor\s*:/gm) ?? []).length;
  if (logicalCpus === 0) throw new ProcfsError("/proc/cpuinfo lists no processor");
  const model = /^model name\s*:\s*(.+)$/m.exec(text)?.[1]?.trim();
  return { logicalCpus, model: model ?? "unknown" };
}

/** A /proc/<pid>/cmdline: NUL-separated arguments. */
export function cmdlineOf(raw: string): string[] {
  const args = raw.split("\0");
  if (args[args.length - 1] === "") args.pop();
  return args;
}

/** A reader of one /proc tree (the real one by default). A process that is gone is `null`, never an error: it exits between the listing and the read. */
export class Proc {
  readonly root: string;

  constructor(root: string = "/proc") {
    this.root = root;
  }

  private read(...parts: string[]): string {
    return readFileSync(join(this.root, ...parts), "utf8");
  }

  private tryRead(...parts: string[]): string | null {
    try {
      return this.read(...parts);
    } catch {
      return null;
    }
  }

  private machine<T>(name: string, parse: (text: string) => T): T {
    try {
      return parse(this.read(name));
    } catch (error) {
      if (error instanceof ProcfsError) throw error;
      throw new ProcfsError(`cannot read /proc/${name}`);
    }
  }

  pids(): number[] {
    return readdirSync(this.root).filter((name) => /^\d+$/.test(name)).map(Number);
  }

  /**
   * The pids, outside `exclude`, with an open fd linked to `target` (a path such as /dev/dxg). A /proc entry that cannot be read
   * (another user's process, or one that is exiting or closes an fd meanwhile) is skipped, never fatal: such a process is not seen, so a holder of another user is not found.
   */
  fdHolders(target: string, exclude: ReadonlySet<number>): number[] {
    const found: number[] = [];
    for (const pid of this.pids()) {
      if (exclude.has(pid)) continue;
      try {
        const dir = join(this.root, String(pid), "fd");
        if (readdirSync(dir).some((fd) => readlinkSync(join(dir, fd)) === target)) found.push(pid);
      } catch {
        // not readable: skipped
      }
    }
    return found;
  }

  stat(pid: number): ProcStat | null {
    const text = this.tryRead(String(pid), "stat");
    if (text === null) return null;
    try {
      return parseStat(text);
    } catch {
      return null; // a half-written line of a process that is exiting
    }
  }

  cmdline(pid: number): string[] | null {
    const text = this.tryRead(String(pid), "cmdline");
    return text === null ? null : cmdlineOf(text);
  }

  loadavg(): { load1Centi: number; load5Centi: number } {
    return this.machine("loadavg", parseLoadavg);
  }

  meminfo(): MemInfo {
    return this.machine("meminfo", parseMeminfo);
  }

  cpuTimes(): { busy: number; total: number } {
    return this.machine("stat", parseCpuStat);
  }

  cpuinfo(): { logicalCpus: number; model: string } {
    return this.machine("cpuinfo", parseCpuinfo);
  }
}

/** What the tree walk reads of /proc: the pids and each one's stat (`Proc` is one). */
export interface TreeSource {
  pids(): number[];
  stat(pid: number): ProcStat | null;
}

const read = (source: TreeSource): Map<number, ProcStat> => {
  const stats = new Map<number, ProcStat>();
  for (const pid of source.pids()) {
    const stat = source.stat(pid);
    if (stat !== null) stats.set(pid, stat);
  }
  return stats;
};

/**
 * The members of the tree of `root`: the root, its descendants by parent, and, when the root leads its own session (a process started detached), every process of that session, so
 * a descendant whose parent exited and was reparented stays counted. A root that shares the caller's session is walked by parent only. Empty when the root is gone.
 */
function membersOf(stats: ReadonlyMap<number, ProcStat>, root: number): ProcStat[] {
  const top = stats.get(root);
  if (top === undefined) return [];
  const children = new Map<number, number[]>();
  for (const stat of stats.values()) children.set(stat.ppid, [...(children.get(stat.ppid) ?? []), stat.pid]);
  const found = new Set<number>();
  const pending = [root];
  for (let pid = pending.pop(); pid !== undefined; pid = pending.pop()) {
    found.add(pid);
    pending.push(...(children.get(pid) ?? []));
  }
  if (top.session === root) for (const stat of stats.values()) if (stat.session === root) found.add(stat.pid);
  return [...found].sort((a, b) => a - b).map((pid) => stats.get(pid) as ProcStat);
}

/** The members of the tree of `root` (`membersOf`) from one reading of `source`; empty when the root is gone. */
export const treeMembers = (source: TreeSource, root: number): ProcStat[] => membersOf(read(source), root);

const cpuMsOf = (members: readonly ProcStat[]): number => ticksToMs(members.reduce((sum, m) => sum + m.utime + m.stime + m.cutime + m.cstime, 0));
const signatureOf = (members: readonly ProcStat[]): string => members.map((m) => `${m.pid}:${m.starttime}:${m.ppid}`).join(",");

/**
 * The CPU of a process and all its members (`membersOf`), in ms: utime + stime + cutime + cstime of each. The children a process has reaped are in its own
 * cutime and cstime and the live ones in theirs, so a child counts once whether it is gone or not, provided the set did not change while it was read
 * (`stableTreeCpuMs` makes sure). `null` when the root is gone.
 */
export function treeCpuMs(source: TreeSource, root: number): number | null {
  const members = membersOf(read(source), root);
  return members.length === 0 ? null : cpuMsOf(members);
}

/** The live (not zombie) pids of the session led by `leader`. */
export function sessionPids(source: TreeSource, leader: number): number[] {
  return [...read(source).values()].filter((stat) => stat.session === leader && stat.state !== "Z").map((stat) => stat.pid).sort((a, b) => a - b);
}

/**
 * `treeCpuMs` taken so that no process is counted twice or lost to an exit between two reads: it reads the tree twice and lists its members once more, and
 * accepts the second reading only when all three agree on the members, each by pid, start time and parent. A tree that keeps changing for `retries` attempts is refused.
 * `null` when the root is gone.
 */
export function stableTreeCpuMs(source: TreeSource, root: number, retries = 5): number | null {
  for (let attempt = 0; attempt < retries; attempt++) {
    const first = membersOf(read(source), root);
    if (first.length === 0) return null;
    const second = membersOf(read(source), root);
    const last = membersOf(read(source), root);
    if (signatureOf(first) === signatureOf(second) && signatureOf(second) === signatureOf(last)) return cpuMsOf(second);
  }
  throw new ProcfsError(`the process tree did not hold still: its members changed during each of ${retries} readings`);
}
