// The tensor audit's digest port of the wave path (ADR-032 section 5.4): the child process behind it, the query it sends (the seat's own channel, own team
// and candidates, never anything of the opponent) and the audit it feeds (a clean record has no mismatch, a flipped digest voids the attempt).
import { withoutTurnChoice } from "@areneon/showdown-bridge";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { enumerateCandidates, decodeRequest, type Observation } from "@areneon/showdown-bridge";
import { AuditPortError, auditModeOf, auditQuery, defaultAuditPort, type DigestPort, digestPorts, processDigestPort } from "../src/native-audit-port.ts";

const script = fileURLToPath(new URL("./support/fake-digest-process.ts", import.meta.url));
const dirs: string[] = [];
afterEach(() => {
  vi.unstubAllEnvs();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});
const scratch = (): string => {
  const dir = mkdtempSync(join(tmpdir(), "areneon-audit-port-"));
  dirs.push(dir);
  return dir;
};
const port = (mode = "ok", env: Record<string, string> = {}) => processDigestPort({ command: process.execPath, args: [script], env: { ...process.env, MODE: mode, ...env } });
const expected = (o: Observation): string => createHash("sha256").update(JSON.stringify(o.log)).digest("hex");

const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
// The committed policy-query samples carry real observations: a Team Preview one and a battle one.
const observations = ["preview", "battle"].map((name) => (JSON.parse(readFileSync(root(`fixtures/contracts/v1/policy-query/valid/${name}.json`), "utf8")) as { observation: Observation }).observation);

describe("the audit query", () => {
  it("is the seat's own channel, own team and the request's candidates, and nothing else", () => {
    const battle = observations.find((o) => o.kind === "battle") as Observation;
    const query = auditQuery(battle);
    expect(Object.keys(query).sort()).toEqual(["candidates", "observation"]);
    expect(Object.keys(query.observation).sort()).toEqual(["kind", "log", "player", "team"]);
    expect(query.observation.log).toEqual(battle.log);
    expect(query.observation.team).toEqual({ team: battle.team.team });
    const last = battle.log[battle.log.length - 1] as string;
    expect(query.candidates).toEqual(enumerateCandidates(withoutTurnChoice(decodeRequest(last.slice("|request|".length)))).candidates.map(({ choice, pending }) => ({ choice, pending })));
    expect(JSON.stringify(query)).not.toMatch(/opponent|foe|seed|manifest/);
  });

  it("carries the opponent sheet block it is given, and has no such key without one", () => {
    const battle = observations.find((o) => o.kind === "battle") as Observation;
    const block = { source: { kind: "revealed-only", hash: "a".repeat(64) }, slots: [] } as never;
    expect(auditQuery(battle, { opponent_sheet: block })).toEqual({ ...auditQuery(battle), opponent_sheet: block });
    expect(Object.keys(auditQuery(battle)).sort()).toEqual(["candidates", "observation"]);
  });

  it("carries the feature rows the decision was played with, and has no such key without them", () => {
    const battle = observations.find((o) => o.kind === "battle") as Observation;
    const rows = { feature_set: "probe-damage/1", feature_set_hash: "b".repeat(64), rows: [] } as never;
    expect(auditQuery(battle, { candidate_features: rows })).toEqual({ ...auditQuery(battle), candidate_features: rows });
    expect(Object.keys(auditQuery(battle, {})).sort()).toEqual(["candidates", "observation"]);
  });

  it("leaves out the slots the seat's own waiting switches take, and says nothing else of them", () => {
    const forced = JSON.parse(readFileSync(root("fixtures/contracts/v1/engine-request/valid/force-switch.json"), "utf8")) as object;
    const battle = observations.find((o) => o.kind === "battle") as Observation;
    const observation = { ...battle, log: [...battle.log.slice(0, -1), `|request|${JSON.stringify(forced)}`] } as unknown as Observation;
    const all = auditQuery(observation);
    const taken = Number(/switch (\d+)/.exec(all.candidates[0]?.choice as string)?.[1]);
    const query = auditQuery(observation, { waiting_switches: [taken] });
    expect(all.candidates.some((c) => c.choice.includes(`switch ${taken}`))).toBe(true);
    expect(query.candidates.some((c) => c.choice.includes(`switch ${taken}`))).toBe(false);
    expect(Object.keys(query).sort()).toEqual(["candidates", "observation"]);
  });

  it("builds the committed shared queries the Python service digests (fixtures/native-loop/audit-queries.json)", () => {
    const shared = JSON.parse(readFileSync(root("fixtures/native-loop/audit-queries.json"), "utf8")) as { queries: { name: string; query: unknown }[] };
    const names = ["preview", "battle", "battle-a2"];
    expect(shared.queries.map((q) => q.name)).toEqual(names);
    for (const [index, name] of names.entries()) {
      const o = (JSON.parse(readFileSync(root(`fixtures/contracts/v1/policy-query/valid/${name}.json`), "utf8")) as { observation: Observation }).observation;
      expect(auditQuery(o)).toEqual((shared.queries[index] as { query: unknown }).query);
    }
  });

  it("refuses an observation whose last line is not a request", () => {
    const o = observations[0] as Observation;
    expect(() => auditQuery({ ...o, log: ["|turn|1"] } as never)).toThrow(AuditPortError);
  });
});

describe("the digest port over a process", () => {
  it("sends only the audit query and returns the service's digest", async () => {
    const seen = join(scratch(), "seen.jsonl");
    const p = port("ok", { SEEN: seen });
    const o = observations[1] as Observation;
    expect(await p.digest(o)).toBe(expected(o));
    expect(await p.digest(observations[0] as Observation)).toBe(expected(observations[0] as Observation));
    await p.close();
    const lines = readFileSync(seen, "utf8").trim().split("\n").map((l) => JSON.parse(l) as { id: number; query: Record<string, unknown> });
    expect(lines.map((l) => l.id)).toEqual([1, 2]);
    // The invariance: the service is never handed the opponent's team, the seed or the manifest, whatever the observation carries.
    for (const line of lines) {
      expect(Object.keys(line).sort()).toEqual(["id", "query"]);
      expect(Object.keys(line.query).sort()).toEqual(["candidates", "observation"]);
      expect(JSON.stringify(line)).not.toMatch(/opponent|foe|seed|manifest|schema_version/);
    }
  });

  it("the negative control: an observation that carries more than the own view is still sent as the own view only", async () => {
    const seen = join(scratch(), "seen.jsonl");
    const p = port("ok", { SEEN: seen });
    const o = { ...(observations[1] as Observation), opponent_team: [{ species: "leak" }] } as never;
    await p.digest(o);
    await p.close();
    expect(readFileSync(seen, "utf8")).not.toMatch(/leak|opponent_team/);
  });

  it.each([
    ["refuse", /refused the query$/],
    ["die", /exited with code 3/],
    ["noready", /exited with code 4|ready/],
    ["garbage", /not JSON/],
    ["wrongid", /another request/],
    ["nodigest", /neither/],
  ])("a service in mode %s is a typed failure that names the rule", async (mode, message) => {
    const p = port(mode);
    await expect(p.digest(observations[0] as Observation)).rejects.toThrow(AuditPortError);
    await expect(port(mode).digest(observations[0] as Observation)).rejects.toThrow(message);
    await p.close();
  });

  it.each([
    ["mute", "audit_start_ms", 3000], // long enough for the stand-in to start and say who it is
    ["hang", "audit_answer_ms", 500],
  ])("kills a service that hangs (%s), names the limit it passed, and starts another for the next attempt", async (mode, kind, limit) => {
    const file = join(scratch(), "pid");
    const env = { ...process.env, MODE: mode, PID: file };
    const p = processDigestPort({ command: process.execPath, args: [script], env, limits: { audit_start_ms: 60_000, audit_answer_ms: 60_000, [kind]: limit } });
    await expect(p.digest(observations[0] as Observation)).rejects.toThrow(new AuditPortError(`the audit digest process hangs: it passed the limit ${kind} = ${limit} of config/native/helper-limits.v1.json`));
    expect(() => process.kill(Number(readFileSync(file, "utf8")), 0)).toThrow("ESRCH");
    env.MODE = "ok";
    expect(await p.digest(observations[0] as Observation)).toBe(expected(observations[0] as Observation));
    await p.close();
  });

  it("does not repeat the child's own words when it refuses a query", async () => {
    await expect(port("refuse").digest(observations[0] as Observation)).rejects.not.toThrow(/holds only/);
  });

  it("a program that cannot start is a typed failure", async () => {
    await expect(processDigestPort({ command: "/nonexistent/areneon-digest" }).digest(observations[0] as Observation)).rejects.toThrow(/could not be started/);
  });

  it("serves requests in order and starts no process until the first one, and close ends it", async () => {
    const p = port();
    await p.close();
    expect(await p.digest(observations[0] as Observation)).toHaveLength(64);
    await p.close();
    await p.close();
  });
});

describe("one digest port over several processes", () => {
  /** A decision of a channel: the first `lines` lines of it. */
  const decision = (channel: string, lines: number): Observation => ({ player: "p1", log: Array.from({ length: lines }, (_, at) => `${channel} ${at}`) }) as unknown as Observation;
  /** Ports that record what they are asked and answer when told to. */
  const recording = (size: number) => {
    const asked: string[][] = [];
    const answers: (() => void)[][] = [];
    let closed = 0;
    const port = digestPorts(size, (): DigestPort => {
      const [log, open] = [[] as string[], [] as (() => void)[]];
      asked.push(log);
      answers.push(open);
      return {
        digest: ({ log: lines }) => new Promise((resolve) => void (log.push(lines.at(-1) as string), open.push(() => resolve(lines.at(-1) as string)))),
        close: () => Promise.resolve(void closed++),
      };
    });
    return { port, asked, answerAll: () => answers.forEach((open) => open.splice(0).forEach((answer) => answer())), closed: () => closed };
  };

  it("serves as many writers at once, and keeps an Episode's decisions on the process that has its channel", async () => {
    const { port: p, asked, answerAll, closed } = recording(2);
    const [a, b] = [p.digest(decision("a", 2)), p.digest(decision("b", 3))];
    expect(asked).toEqual([["a 1"], ["b 2"]]); // the second did not wait for the first
    answerAll();
    expect(await Promise.all([a, b])).toEqual(["a 1", "b 2"]);
    const later = [p.digest(decision("b", 4)), p.digest(decision("a", 5)), p.digest(decision("a", 6))];
    expect(asked).toEqual([["a 1", "a 4", "a 5"], ["b 2", "b 3"]]);
    answerAll();
    await Promise.all(later);
    // A new Episode goes to a process nobody waits for.
    const busy = p.digest(decision("a", 7));
    const next = p.digest(decision("c", 1));
    expect(asked[1]).toEqual(["b 2", "b 3", "c 0"]);
    answerAll();
    await Promise.all([busy, next]);
    await p.close();
    expect(closed()).toBe(2);
  });

  it("does not take the other seat's or a shorter channel for the same one", async () => {
    const { port: p, asked, answerAll } = recording(2);
    const held = p.digest(decision("a", 3));
    const others = [p.digest({ ...decision("a", 4), player: "p2" }), p.digest(decision("a", 3))];
    expect(asked).toEqual([["a 2", "a 2"], ["a 3"]]);
    answerAll();
    await Promise.all([held, ...others]);
  });

  it("gives the digests of one process, and passes on the failure of any", async () => {
    const p = digestPorts(3, () => port());
    expect(await Promise.all(observations.map((o) => p.digest(o)))).toEqual(observations.map(expected));
    await p.close();
    const dead = digestPorts(2, () => port("die"));
    await expect(dead.digest(observations[0] as Observation)).rejects.toThrow(/exited with code 3/);
    await dead.close();
  });

  it("has at least one process", () => {
    for (const size of [0, 1.5]) expect(() => digestPorts(size, () => port())).toThrow("a whole number of at least 1");
  });
});

describe("the audit setting", () => {
  it("defaults to a full audit and names the sampled stride", () => {
    expect(auditModeOf({})).toEqual({ mode: "full" });
    expect(auditModeOf({ ARENEON_NATIVE_AUDIT: "full" })).toEqual({ mode: "full" });
    expect(auditModeOf({ ARENEON_NATIVE_AUDIT: "sampled:8" })).toEqual({ mode: "sampled", stride: 8 });
  });

  it.each(["off", "sampled", "sampled:0", "sampled:1.5", "sampled:x", "some"])("refuses %s: the wave path is audited, full or sampled", (value) => {
    expect(() => auditModeOf({ ARENEON_NATIVE_AUDIT: value })).toThrow(AuditPortError);
  });

  it("the default port reads its command from ARENEON_AUDIT_COMMAND, a JSON list", () => {
    vi.stubEnv("ARENEON_AUDIT_COMMAND", "");
    expect(() => defaultAuditPort()).toThrow("ARENEON_AUDIT_COMMAND");
    for (const bad of ["not json", "[]", "[1]"]) {
      vi.stubEnv("ARENEON_AUDIT_COMMAND", bad);
      expect(() => defaultAuditPort()).toThrow(/JSON list/);
    }
    vi.stubEnv("ARENEON_AUDIT_COMMAND", JSON.stringify([process.execPath, script]));
    expect(defaultAuditPort().digest).toBeTypeOf("function");
  });
});
