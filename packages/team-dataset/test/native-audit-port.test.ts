// The tensor audit's digest port of the wave path (ADR-032 section 5.4): the child process behind it, the query it sends (the seat's own channel, own team
// and candidates, never anything of the opponent) and the audit it feeds (a clean record has no mismatch, a flipped digest voids the attempt).
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { enumerateCandidates, decodeRequest, type Observation } from "@areneon/showdown-bridge";
import { AuditPortError, auditModeOf, auditQuery, defaultAuditPort, processDigestPort } from "../src/native-audit-port.ts";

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
    expect(query.candidates).toEqual(enumerateCandidates(decodeRequest(last.slice("|request|".length))).candidates.map(({ choice, pending }) => ({ choice, pending })));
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
