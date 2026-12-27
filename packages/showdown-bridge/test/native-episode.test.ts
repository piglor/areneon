import { beforeAll, describe, expect, it } from "vitest";
import { jcs, type Json } from "../src/canonical-json.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import {
  type BattleRecord,
  type Engine,
  episodeFromRecord,
  type EpisodeSource,
  loadEngine,
  NativeRecordError,
  nativeEpisodeSource,
  nativeSeatEpisodes,
  type GenerationTeamPool,
  type NativeGameRecord,
  type NativePool,
  runBattle,
  stampTeam,
  syntheticTeamHashes,
  teamHash,
} from "../src/index.ts";
import {
  loadRandomCorpus,
  pendingFirstActor,
  playRandomBattle,
  RANDOM_MAX_TURNS,
  UNAVAILABLE_DIR,
} from "../src/random-corpus.ts";
import { seatEpisodes } from "../src/league-generation.ts";
import { firstLegal, syntheticTeam } from "../src/golden.ts";

let engine: Engine;
beforeAll(() => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
});

const PLAYERS = ["p1", "p2"] as const;
const POLICY = "native-wave@test";

/** What the native loop spills of a battle: the BattleRecord without its omniscient log or verdicts. */
function toNative(record: BattleRecord, teams: { p1: unknown[]; p2: unknown[] }): {
  native: NativeGameRecord;
  pool: NativePool;
} {
  const native: NativeGameRecord = {
    plan_index: 0,
    seed: record.seed,
    attempt: 0,
    ledger_hash: "0".repeat(64),
    team_indices: { p1: 0, p2: 1 },
    channels: structuredClone(record.channels),
    team_hashes: { ...record.team_hashes },
    request_hashes: {
      p1: record.requests.p1.map((r) => r.request_hash),
      p2: record.requests.p2.map((r) => r.request_hash),
    },
    choices: structuredClone(record.choices),
    decisions: record.choices.map(({ player, request_seq }) => ({ player, request_seq, rows: null, tensor_sha256: "1".repeat(64) })),
    winner: record.winner,
    turns: record.turns,
  };
  return { native, pool: { teams: [teams.p1, teams.p2] as NativePool["teams"], manifest: record.manifest } };
}

async function bothEpisodes(source: EpisodeSource, teams: { p1: unknown[]; p2: unknown[] }) {
  const known = syntheticTeamHashes([teamHash(teams.p1), teamHash(teams.p2)]);
  const stamp = (sets: unknown[]) => stampTeam(sets as never, known);
  const out = {} as Record<"p1" | "p2", string>;
  for (const player of PLAYERS) {
    const rival = player === "p1" ? "p2" : "p1";
    const episode = await episodeFromRecord(source, player, {
      team: stamp(teams[player]),
      opponent_team: stamp(teams[rival]),
      known_synthetic: known,
      behaviour_policy_id: POLICY,
    });
    out[player] = jcs(episode as unknown as Json);
  }
  return out;
}

async function expectIdentical(record: BattleRecord, teams: { p1: unknown[]; p2: unknown[] }) {
  const { native, pool } = toNative(record, teams);
  const viaNative = await bothEpisodes(nativeEpisodeSource(native, pool), teams);
  const viaA1 = await bothEpisodes(record, teams);
  expect(viaNative).toEqual(viaA1);
  return { native, pool };
}

describe("nativeEpisodeSource", () => {
  it("gives Episodes byte-identical to the A1 path on committed random battles, both seats", async () => {
    for (const battle of loadRandomCorpus().slice(0, 4)) {
      const { id, seed, actor_seeds, teams } = battle;
      const record = await playRandomBattle(engine, { id, seed, actor_seeds, teams });
      await expectIdentical(record, teams);
    }
  }, 120_000);

  it("keeps the refused pending choices of the [Unavailable choice] corpus", async () => {
    for (const battle of loadRandomCorpus(UNAVAILABLE_DIR)) {
      const { id, seed, actor_seeds, teams } = battle;
      const record = await playRandomBattle(engine, { id, seed, actor_seeds, teams }, pendingFirstActor);
      expect(record.choices.some((c) => c.refused !== undefined), id).toBe(true);
      await expectIdentical(record, teams);
    }
  }, 120_000);

  it("takes a turn-cap game as a tie with the cap's turns", async () => {
    const teams = { p1: syntheticTeam(), p2: syntheticTeam() };
    const record = await runBattle({
      engine,
      formatId: GOLDEN_FORMAT,
      seed: "sodium,000102030405060708090a0b0c0d0e0f",
      teams,
      actors: { p1: firstLegal, p2: firstLegal },
      maxTurns: 3,
    });
    expect(record.winner).toBeNull();
    expect(record.turns).toBeGreaterThanOrEqual(3);
    expect(RANDOM_MAX_TURNS).toBeGreaterThan(3);
    await expectIdentical(record, teams);
  }, 60_000);
});

describe("nativeEpisodeSource refusals", () => {
  let record: BattleRecord;
  let teams: { p1: unknown[]; p2: unknown[] };
  beforeAll(async () => {
    const battle = loadRandomCorpus()[0] as ReturnType<typeof loadRandomCorpus>[number];
    const { id, seed, actor_seeds } = battle;
    teams = battle.teams;
    record = await playRandomBattle(engine, { id, seed, actor_seeds, teams: battle.teams });
  }, 60_000);

  const code = (f: () => unknown): string | undefined => {
    try {
      f();
    } catch (error) {
      expect(error).toBeInstanceOf(NativeRecordError);
      return (error as NativeRecordError).code;
    }
    return undefined;
  };

  it("refuses a team index outside the pool", () => {
    const { native, pool } = toNative(record, teams);
    native.team_indices.p2 = 7;
    expect(code(() => nativeEpisodeSource(native, pool))).toBe("bad_team_index");
  });

  it("refuses a team hash that is not the pool team's, quoting nothing", () => {
    const { native, pool } = toNative(record, teams);
    native.team_hashes.p1 = "f".repeat(64);
    expect(code(() => nativeEpisodeSource(native, pool))).toBe("team_hash_mismatch");
    try {
      nativeEpisodeSource(native, pool);
    } catch (error) {
      expect((error as Error).message).not.toContain("ffff");
    }
  });

  it("refuses a recorded request hash that differs from the channel's request line", () => {
    const { native, pool } = toNative(record, teams);
    native.request_hashes.p1[1] = "a".repeat(64);
    expect(code(() => nativeEpisodeSource(native, pool))).toBe("request_hash_mismatch");
  });

  it("refuses a channel with a missing request line", () => {
    const { native, pool } = toNative(record, teams);
    const at = native.channels.p1.findIndex((l, i) => i > 0 && l.startsWith("|request|"));
    native.channels.p1.splice(at, 1);
    expect(code(() => nativeEpisodeSource(native, pool))).toBe("request_hash_mismatch");
  });

  it("refuses a channel that holds a line only the opponent may see", () => {
    const { native, pool } = toNative(record, teams);
    native.channels.p1.splice(2, 0, "|split|p2");
    expect(code(() => nativeEpisodeSource(native, pool))).toBe("bad_channel");
  });

  it("refuses a choice for a request the channel does not hold, and a decision with no choice", () => {
    const a = toNative(record, teams);
    a.native.choices.push({ player: "p1", request_seq: a.native.request_hashes.p1.length + 1, choice: "default" });
    expect(code(() => nativeEpisodeSource(a.native, a.pool))).toBe("missing_request");
    const b = toNative(record, teams);
    b.native.decisions.push({ player: "p2", request_seq: 999, rows: null, tensor_sha256: "1".repeat(64) });
    expect(code(() => nativeEpisodeSource(b.native, b.pool))).toBe("bad_decision");
  });

  it("refuses a record whose JSON is not shaped as typed, with a NativeRecordError", () => {
    const mutate = (f: (n: NativeGameRecord) => void) => {
      const { native, pool } = toNative(record, teams);
      f(native);
      return code(() => nativeEpisodeSource(native, pool));
    };
    expect(mutate((n) => ((n.choices[0] as { player: string }).player = "p3"))).toBe("bad_shape");
    expect(mutate((n) => ((n.decisions[0] as { player: string }).player = "x"))).toBe("bad_shape");
    expect(mutate((n) => delete (n.request_hashes as Partial<typeof n.request_hashes>).p2)).toBe("bad_shape");
    expect(mutate((n) => ((n as { channels: unknown }).channels = null))).toBe("bad_shape");
    expect(code(() => nativeEpisodeSource(null as never, toNative(record, teams).pool))).toBe("bad_shape");
  });
});

describe("nativeSeatEpisodes", () => {
  const sides = { p1: "native-wave@test", p2: "random-legal@v1" };
  const RUN = "run-native-seat";

  /** The pool the plan drew from: the two teams, sorted by hash as a plan's pool is. */
  function poolOf(teams: { p1: unknown[]; p2: unknown[] }): { pool: GenerationTeamPool; indices: Record<"p1" | "p2", number> } {
    const sets = [teams.p1, teams.p2] as unknown as GenerationTeamPool["teams"][number][];
    const order = sets.map((s, i) => ({ s, h: teamHash(s), i })).sort((a, b) => (a.h < b.h ? -1 : 1));
    const indexOf = (i: number) => order.findIndex((o) => o.i === i);
    return {
      pool: {
        teams: order.map((o) => o.s),
        hashes: order.map((o) => o.h),
        known_synthetic: syntheticTeamHashes(order.map((o) => o.h)),
      },
      indices: { p1: indexOf(0), p2: indexOf(1) },
    };
  }

  it("is byte-identical to seatEpisodes on the A1 record of committed battles, collection included", async () => {
    for (const battle of loadRandomCorpus().slice(0, 3)) {
      const { id, seed, actor_seeds, teams } = battle;
      const record = await playRandomBattle(engine, { id, seed, actor_seeds, teams });
      const { pool, indices } = poolOf(teams);
      const { native } = toNative(record, teams);
      native.team_indices = indices;
      const viaNative = await nativeSeatEpisodes(native, pool, RUN, sides, record.manifest);
      const viaA1 = await seatEpisodes(record, indices, pool, RUN, sides);
      expect(viaNative.map((e) => jcs(e as unknown as Json))).toEqual(viaA1.map((e) => jcs(e as unknown as Json)));
      expect(viaNative.map((e) => e.provenance.collection?.kind)).toEqual(["league", "league"]);
    }
  }, 120_000);

  it("stamps a team outside known_synthetic as private, so the Episode is private", async () => {
    const battle = loadRandomCorpus()[0] as ReturnType<typeof loadRandomCorpus>[number];
    const record = await playRandomBattle(engine, battle);
    const { pool, indices } = poolOf(battle.teams);
    const { native } = toNative(record, battle.teams);
    native.team_indices = indices;
    const unknown = { ...pool, known_synthetic: syntheticTeamHashes([]) };
    const episodes = await nativeSeatEpisodes(native, unknown, RUN, sides, record.manifest);
    expect(episodes.every((e) => e.data_class === "private")).toBe(true);
  }, 60_000);

  it("stores the private class floor for a pool with others' teams, as the Showdown writer does, also when both teams are generated ones", async () => {
    const battle = loadRandomCorpus()[0] as ReturnType<typeof loadRandomCorpus>[number];
    const record = await playRandomBattle(engine, battle);
    const { pool, indices } = poolOf(battle.teams);
    const { native } = toNative(record, battle.teams);
    native.team_indices = indices;
    const mixed = { ...pool, private: [{ source: "public" as const, snapshot_hash: "a".repeat(64), count: 1, share_permille: 1, holdout: [false] }] };
    const episodes = await nativeSeatEpisodes(native, mixed, RUN, sides, record.manifest);
    expect(episodes.map((e) => [e.data_class, (e.provenance.collection as { class_floor?: string }).class_floor])).toEqual([["private", "private"], ["private", "private"]]);
    expect(episodes.map((e) => jcs(e as unknown as Json))).toEqual((await seatEpisodes(record, indices, mixed, RUN, sides)).map((e) => jcs(e as unknown as Json)));
  }, 60_000);

  it("refuses a record whose team index names another pool team", async () => {
    const battle = loadRandomCorpus()[0] as ReturnType<typeof loadRandomCorpus>[number];
    const record = await playRandomBattle(engine, battle);
    const { pool, indices } = poolOf(battle.teams);
    const { native } = toNative(record, battle.teams);
    native.team_indices = { p1: indices.p2, p2: indices.p1 };
    await expect(nativeSeatEpisodes(native, pool, RUN, sides, record.manifest)).rejects.toMatchObject({ code: "team_hash_mismatch" });
  }, 60_000);
});
