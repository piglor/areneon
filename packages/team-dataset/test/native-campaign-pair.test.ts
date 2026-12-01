// The campaign's learned-pair mix (#1607, ADR-031 section 2: "a frozen pair's sampled play"): a fourth mix whose seats are a pair's
// sampled play behind a worker, the actor mix recorded in the shards' source, and the read-only reading of a run's newest generation.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { actorRule, loadEngine, type PolicyClient, type PolicyQueryInput, showdownBattleBackend } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { FRESH_MIXES, freshSpec, loadInteractionClasses, poolHash, traceOf } from "../src/differential-battle.ts";
import { campaignSeed, type CampaignSource, expectedBattle } from "../src/native-campaign.ts";
import { readShard, runShard } from "../src/native-campaign-cli.ts";
import { PAIR_MIXES, pairActorFactory, readPairIdentity } from "../src/native-campaign-pair.ts";
import { armPool } from "../src/native-engine-arm-cli.ts";

const FORMAT = "gen9championsvgc2026regmc";
const engine = loadEngine();
const COMMIT = "a".repeat(40);
const tmp = (): string => mkdtempSync(join(tmpdir(), "pair-"));
let pool: ReturnType<typeof armPool>;
beforeAll(() => {
  pool = armPool(engine);
}, 120_000);

function standIn(): PolicyClient & { queries: PolicyQueryInput[]; games: Set<string> } {
  const queries: PolicyQueryInput[] = [];
  const games = new Set<string>();
  return {
    queries,
    games,
    ask(battle, query) {
      queries.push(query);
      games.add(battle);
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      return Promise.resolve({ schema_version: 1, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" } as never);
    },
  };
}

describe("the learned-pair mix", () => {
  it("is the fourth mix: battle i takes the mixes in turn, and the first three keep the draws they had", () => {
    expect(PAIR_MIXES).toEqual([...FRESH_MIXES, "pair"]);
    const seed = campaignSeed({ backend_commit: COMMIT });
    const plain = freshSpec(seed, pool, 0, FORMAT, 30);
    const withPair = freshSpec(seed, pool, 0, FORMAT, 30, PAIR_MIXES);
    expect(withPair.battle_id).toBe("fresh/uniform-all/0");
    expect(withPair.seed).toBe(plain.seed);
    expect(freshSpec(seed, pool, 3, FORMAT, 30, PAIR_MIXES).battle_id).toBe("fresh/pair/3");
    expect(freshSpec(seed, pool, 7, FORMAT, 30, PAIR_MIXES).battle_id).toBe("fresh/pair/7");
    // Without the argument the three mixes are drawn exactly as before.
    expect(freshSpec(seed, pool, 3, FORMAT, 30).battle_id).toBe("fresh/uniform-all/3");
  });

  it("gives the same seed and teams from the source's actor mix alone (the ledger's check needs no worker)", () => {
    const source: CampaignSource = { fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30, actor_mix: { mixes: [...PAIR_MIXES] } };
    const want = freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES);
    expect(expectedBattle(source, pool, 3).seed).toBe(want.seed);
    expect(expectedBattle({ fork_commit: COMMIT, pool_hash: source.pool_hash, format_id: FORMAT, max_turns: 30 }, pool, 3).seed).not.toBe(want.seed);
  });

  it("plays both seats of a pair battle through the client in sample mode, one named game per seat, and records a trace", async () => {
    const client = standIn();
    const factory = pairActorFactory({ engine, formatId: FORMAT, client, policy_id: `policy:${"b".repeat(64)}`, known_synthetic: pool.known_synthetic });
    const spec = freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES, factory);
    const trace = await traceOf(engine, spec);
    expect(trace.battle_id).toBe("fresh/pair/3");
    expect(trace.steps.length).toBeGreaterThan(2);
    expect(client.queries.length).toBeGreaterThan(2);
    expect(client.queries.every((q) => q.sampling.kind === "sample")).toBe(true);
    expect([...client.games].sort()).toEqual(["campaign-3-p1", "campaign-3-p2"]);
  }, 300_000);

  it("refuses to play a pair battle without a pair", () => {
    const spec = freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, 3, FORMAT, 30, PAIR_MIXES);
    expect(() => (spec.actors.p1 as (...a: unknown[]) => unknown)({}, {})).toThrow("pair");
  });
});

describe("the shards record the actor mix", () => {
  it("every line's source carries it, a run with another mix is not resumed, and a source without one keeps today's bytes", async () => {
    const mixed: CampaignSource = { fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30, actor_mix: { mixes: [...FRESH_MIXES] } };
    const ports = (source: CampaignSource) => ({
      record: async (index: number) => ({ trace: await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, index, FORMAT, 30)), ms: 1 }),
      natural: showdownBattleBackend(engine) as never,
      forced: showdownBattleBackend(engine) as never,
      classes: loadInteractionClasses(),
      source,
    });
    const out = join(tmp(), "s.jsonl");
    await runShard(ports(mixed), [0, 1], 2, out);
    expect(readShard(out).every((b) => JSON.stringify(b.source.actor_mix) === JSON.stringify({ mixes: [...FRESH_MIXES] }))).toBe(true);
    await expect(runShard(ports({ ...mixed, actor_mix: { mixes: [...PAIR_MIXES] } }), [0, 1], 2, out)).rejects.toThrow("another corpus");
    const bare = join(tmp(), "b.jsonl");
    const { actor_mix: _drop, ...plain } = mixed;
    await runShard(ports(plain), [0, 1], 1, bare);
    expect(Object.keys(readShard(bare)[0]?.source ?? {})).toEqual(["fork_commit", "pool_hash", "format_id", "max_turns"]);
  }, 300_000);
});

describe("reading a run's pair", () => {
  const make = (generations: Record<number, { battle: string; preview: string }>): string => {
    const dir = tmp();
    writeFileSync(join(dir, "run-config.json"), JSON.stringify({ lineage_id: "l", model: {}, generation: {} }));
    for (const [g, pair] of Object.entries(generations)) {
      const gdir = join(dir, "generations", `g${String(g).padStart(6, "0")}`);
      mkdirSync(join(gdir, "members", "m0", "records"), { recursive: true });
      writeFileSync(join(gdir, "manifest.json"), JSON.stringify({ generation: Number(g), run_config_hash: "c".repeat(64), members: { m0: { checkpoints: pair } } }));
      for (const role of ["battle", "preview"] as const) writeFileSync(join(gdir, "members", "m0", "records", `${role}.json`), JSON.stringify({ checkpoint_id: pair[role], encoder_version: "enc1:x", run_config_hash: "c".repeat(64), lineage_id: "l" }));
    }
    return dir;
  };
  it("takes the newest committed generation by default and reads only", () => {
    const dir = make({ 3: { battle: "1".repeat(64), preview: "2".repeat(64) }, 12: { battle: "3".repeat(64), preview: "4".repeat(64) } });
    const before = JSON.stringify(readdirDeep(dir));
    const found = readPairIdentity(dir);
    expect(found.generation).toBe(12);
    expect(found.checkpoints).toEqual({ battle: "3".repeat(64), preview: "4".repeat(64) });
    expect(found.encoder_version).toBe("enc1:x");
    expect(readPairIdentity(dir, 3).checkpoints.battle).toBe("1".repeat(64));
    expect(JSON.stringify(readdirDeep(dir))).toBe(before);
  });
  it("refuses a generation that is not there and a directory with none", () => {
    const dir = make({ 3: { battle: "1".repeat(64), preview: "2".repeat(64) } });
    expect(() => readPairIdentity(dir, 4)).toThrow("generation");
    expect(() => readPairIdentity(tmp())).toThrow("generation");
    expect(existsSync(dir)).toBe(true);
    expect(readFileSync(join(dir, "run-config.json"), "utf8")).toContain("lineage");
  });
});

import { readdirSync, statSync } from "node:fs";
function readdirDeep(dir: string): string[] {
  return readdirSync(dir, { recursive: true }).map((p) => `${String(p)}:${statSync(join(dir, String(p))).mtimeMs}`).sort();
}
