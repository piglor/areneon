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
