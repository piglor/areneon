// The start-up breakdown: roles from command lines over a fake process tree, the cold and warm median of each role, the phase lines as the processes
// write them (a malformed line skipped, a line still being written left for the next read), and the closed reader and journal text of a record's startup.
import { appendFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { ProcStat } from "../../src/throughput/procfs.ts";
import { parsePhaseLine, PhaseLogReader, readStartup, renderStartup, roleDelta, roleOf, rolesOf, sumPhases, treeCpuByRole } from "../../src/throughput/startup.ts";
import { tempDir } from "./support.ts";

const stat = (pid: number, ppid: number, utime: number, cutime = 0, session = 10): ProcStat => ({ pid, comm: "x", state: "S", ppid, pgrp: pid, session, utime, stime: 0, cutime, cstime: 0, threads: 1, starttime: 1, rssPages: 0 });

describe("a process's role", () => {
  it("is told by an argument of its command line, first match first, else other", () => {
    expect(roleOf(["python", "-m", "areneon_ml.native_play.service", "--worker-bin", "/x/areneon-wave-worker"])).toBe("service");
    expect(roleOf(["/x/bin/areneon-wave-worker", "--policy", "ring"])).toBe("wave_worker");
    expect(roleOf(["python", "-m", "areneon_ml.worker"])).toBe("policy_worker");
    expect(roleOf(["python", "-m", "areneon_ml.loop.digest_service"])).toBe("digest");
    expect(roleOf(["node", "battle_server.js"])).toBe("battle_server");
    expect(roleOf(["node", "packages/team-dataset/scripts/play-generation.ts", "--session"])).toBe("play");
    expect(roleOf(["sleep", "1"])).toBe("other");
    expect(roleOf(null)).toBe("other");
  });
});

describe("the tree's CPU by role", () => {
  it("adds each member's own and reaped CPU under its role, and is null when the root is gone", () => {
    const rows = [stat(10, 1, 100, 40), stat(11, 10, 50), stat(12, 10, 30), stat(13, 12, 5), stat(99, 1, 1000, 0, 99)];
    const argv: Record<number, string[]> = { 10: ["node", "play-generation.ts"], 11: ["python", "-m", "areneon_ml.native_play.service"], 12: ["areneon-wave-worker"], 13: ["areneon-wave-worker"] };
    const source = { pids: () => rows.map((r) => r.pid), stat: (pid: number) => rows.find((r) => r.pid === pid) ?? null, cmdline: (pid: number) => argv[pid] ?? null };
    expect(treeCpuByRole(source, 10)).toEqual({ play: 1400, service: 500, wave_worker: 350 });
    expect(treeCpuByRole(source, 7)).toBeNull();
  });
});

describe("each role's cold and warm CPU", () => {
  it("is the cold generation's and the warm generations' median, the lower and upper middles' mean rounded down for an even count", () => {
    expect(rolesOf([{ a: 10, b: 5 }, { a: 1 }, { a: 4, b: 2 }])).toEqual([
      { role: "a", cold_cpu_ms: 10, warm_cpu_ms: 2 },
      { role: "b", cold_cpu_ms: 5, warm_cpu_ms: 1 },
    ]);
    expect(rolesOf([{ a: 10 }, { a: 1 }, { a: 7 }, { a: 3 }])).toEqual([{ role: "a", cold_cpu_ms: 10, warm_cpu_ms: 3 }]);
    expect(rolesOf([{ a: 10 }])).toEqual([]);
    expect(rolesOf([])).toEqual([]);
  });

  it("comes from the differences of two readings, a role absent from one counting 0", () => {
    expect(roleDelta({ a: 5, b: 3 }, { a: 9, c: 2 })).toEqual({ a: 4, b: -3, c: 2 });
  });
});

describe("a phase line", () => {
  it("is exactly cpu_ms, phase, process and wall_ms, whole numbers and names", () => {
    expect(parsePhaseLine('{"cpu_ms":3,"phase":"init","process":"service","wall_ms":4}')).toEqual({ process: "service", phase: "init", cpu_ms: 3, wall_ms: 4 });
    for (const bad of ["nope", "[]", "null", '{"cpu_ms":3,"phase":"init","process":"service"}', '{"cpu_ms":3,"phase":"init","process":"service","wall_ms":4,"x":1}', '{"cpu_ms":-1,"phase":"init","process":"service","wall_ms":4}', '{"cpu_ms":1.5,"phase":"init","process":"service","wall_ms":4}', '{"cpu_ms":1,"phase":"","process":"service","wall_ms":4}', '{"cpu_ms":1,"phase":"init","process":2,"wall_ms":4}']) {
      expect(parsePhaseLine(bad)).toBeNull();
    }
  });

  it("is summed per process and phase, sorted by process then phase", () => {
    const lines = [
      { process: "service", phase: "init", cpu_ms: 1, wall_ms: 2 },
      { process: "play", phase: "pool_load", cpu_ms: 5, wall_ms: 6 },
      { process: "service", phase: "gate", cpu_ms: 3, wall_ms: 3 },
      { process: "service", phase: "init", cpu_ms: 10, wall_ms: 20 },
    ];
    expect(sumPhases(lines)).toEqual([
      { process: "play", phase: "pool_load", cpu_ms: 5, wall_ms: 6 },
      { process: "service", phase: "gate", cpu_ms: 3, wall_ms: 3 },
      { process: "service", phase: "init", cpu_ms: 11, wall_ms: 22 },
    ]);
  });
});

describe("the phase log reader", () => {
  it("returns the complete lines written since its last read, keeps a line still being written for the next, and reads nothing from a missing file", () => {
    const path = join(tempDir(), "phases.jsonl");
    const reader = new PhaseLogReader(path);
    expect(reader.take()).toEqual([]);
    writeFileSync(path, '{"cpu_ms":1,"phase":"a","process":"p","wall_ms":1}\nbad\n{"cpu_ms":2,"phase":"b",');
    expect(reader.take()).toEqual([{ process: "p", phase: "a", cpu_ms: 1, wall_ms: 1 }]);
    expect(reader.take()).toEqual([]);
    appendFileSync(path, '"process":"p","wall_ms":2}\n');
    expect(reader.take()).toEqual([{ process: "p", phase: "b", cpu_ms: 2, wall_ms: 2 }]);
  });
});

describe("a record's startup", () => {
  const startup = { roles: [{ role: "service", cold_cpu_ms: 30_000, warm_cpu_ms: 9000 }, { role: "play", cold_cpu_ms: 110_000, warm_cpu_ms: 90_000 }, { role: "digest", cold_cpu_ms: 8000, warm_cpu_ms: 8000 }, { role: "battle_server", cold_cpu_ms: 8000, warm_cpu_ms: 8000 }], phases: [{ process: "service", phase: "init", cpu_ms: 3000, wall_ms: 4000 }] };

  it("is read closed: exactly roles and phases, each entry its fields with whole numbers", () => {
    expect(readStartup(startup)).toEqual(startup);
    expect(readStartup({ roles: [{ role: "x", cold_cpu_ms: -5, warm_cpu_ms: 2 }], phases: [] })).not.toBeNull();
    for (const bad of [null, [], "x", { roles: [] }, { roles: [], phases: [], x: 1 }, { roles: {}, phases: [] }, { roles: [null], phases: [] }, { roles: [{ role: "x", cold_cpu_ms: 1.5, warm_cpu_ms: 2 }], phases: [] }, { roles: [{ role: 1, cold_cpu_ms: 1, warm_cpu_ms: 2 }], phases: [] }, { roles: [{ role: "x", cold_cpu_ms: 1 }], phases: [] }, { roles: [], phases: [{ process: "s", phase: "i", cpu_ms: 1 }] }, { roles: [], phases: [null] }]) {
      expect(readStartup(bad)).toBeNull();
    }
  });

  it("renders each role's share of the cold start, largest first and equals by name, then the phases", () => {
    const text = renderStartup("r1", startup).join("\n");
    expect(text).toContain("### r1");
    expect(text.indexOf("| service | 30000 | 9000 | 21000 |")).toBeLessThan(text.indexOf("| play | 110000 | 90000 | 20000 |"));
    expect(text.indexOf("| battle_server |")).toBeLessThan(text.indexOf("| digest |"));
    expect(text).toContain("| service | init | 3000 | 4000 |");
  });
});
