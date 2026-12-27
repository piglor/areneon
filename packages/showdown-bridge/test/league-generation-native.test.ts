// The native play seam of a generation (ADR-032 section 7, N7 S7e): games the route names are played by the native backend port and
// written as Episodes by the native writer; every other game of the generation is played as it always was. With the seam absent,
// or routing nothing, every entry is the one today's path writes.
import { activeFormatSample } from "../src/active-sample.ts";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { actorRule } from "../src/actor-rule.ts";
import { GOLDEN_FORMAT, firstLegal } from "../src/golden.ts";
import { type Engine, loadEngine, type NativeGameRecord, type NativeSkip, type PolicyClient, skipCap } from "../src/index.ts";
import { type GamePlan, type GenerationOptions, planGeneration, playEntries, playGeneration, poolShape, trainingTeamPool, type TrainingPool } from "../src/league-generation.ts";
import { buildLeagueRunRecord } from "../src/league-run-record.ts";
import { EncoderCapacityError, PolicyProtocolError } from "../src/policy-protocol.ts";
import { runBattle } from "../src/runner.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";
import { ACTIVE_OPEN_FORMAT } from "../src/active-regulation.ts";

const engine: Engine = loadEngine();
const sample = (name: string): unknown => activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/valid/${name}.json`), "utf8")) as Record<string, unknown>);
const config = readTrainingRunConfig(sample("tiny"));
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
let pool: TrainingPool;
let dir: string;

function client(): PolicyClient & { beginGame: () => Promise<void> } {
  return {
    beginGame: () => Promise.resolve(),
    ask(_battle, query) {
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const });
    },
  };
}

beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-native-play-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** A stand-in native backend: the pinned engine played with first-legal seats, spilled as NativeGameRecords (no omniscient log). */
async function* nativePlay(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
  for (const entry of entries) {
    const record = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[entry.teams.p1] as never, p2: pool.teams[entry.teams.p2] as never }, actors: { p1: firstLegal, p2: firstLegal }, maxTurns: config.generation.max_turns });
    yield {
      plan_index: entry.game,
      seed: record.seed,
      attempt: 1,
      ledger_hash: "0".repeat(64),
      team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 },
      channels: structuredClone(record.channels),
      team_hashes: { ...record.team_hashes },
      request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) },
      choices: structuredClone(record.choices),
      decisions: [],
      winner: record.winner,
      turns: record.turns,
    };
  }
}

const opts = (name: string, change: Partial<GenerationOptions> = {}): GenerationOptions => {
  const out = join(dir, name);
  mkdirSync(join(out, "episodes"), { recursive: true });
  return { engine, config, generation: 1, policy_id: POLICY, client: client(), pool, episodes_dir: join(out, "episodes"), ...change };
};
const stored = (entries: Awaited<ReturnType<typeof playEntries>>): string[] => entries.flatMap((e) => e.stored ?? []).map((s) => s.hash).sort();

describe("the native play seam", () => {
  it("with the seam routing nothing, plays every game as today's path does, under the routed id", async () => {
    const plain = await playEntries(opts("plain"));
    const none = await playEntries(opts("none", { routed_policy_id: ROUTED, native: { route: () => new Set(), play: nativePlay, writers: 2 } }));
    const routedOnly = await playEntries(opts("routed", { policy_id: ROUTED }));
    expect(none.map((e) => e.row.engine)).toEqual(none.map(() => "showdown"));
    expect(none.map(({ row: { engine: _e, ...row }, ...rest }) => ({ ...rest, row }))).toEqual(routedOnly);
    expect(routedOnly.every((e) => !("engine" in e.row))).toBe(true);
    expect(plain.length).toBe(none.length);
  }, 300_000);

  it("plays the routed games natively under the routed id, the rest on Showdown, in plan order, all in one episodes directory", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const native = new Set(plan.filter((e) => e.game % 2 === 0).map((e) => e.game));
    const played = await playEntries(opts("mixed", { routed_policy_id: ROUTED, native: { route: (entries) => new Set(entries.filter((e) => native.has(e.game)).map((e) => e.game)), play: nativePlay, writers: 2 } }));
    expect(played.map((e) => e.game)).toEqual(plan.map((e) => e.game));
    for (const entry of played) {
      const ids = (entry.stored ?? []).map((s) => s.behaviour_policy_id).filter((id) => id.startsWith("policy:"));
      const own = native.has(entry.game) ? POLICY : ROUTED;
      expect(ids.length).toBeGreaterThan(0);
      expect(ids.every((id) => id === own)).toBe(true);
      expect(entry.row.outcome).toBe("played");
      expect(entry.row.engine).toBe(native.has(entry.game) ? "native" : "showdown");
    }
    const files = readdirSync(join(dir, "mixed", "episodes")).filter((n) => n.endsWith(".json")).map((n) => n.replace(".json", "")).sort();
    expect(files).toEqual(stored(played));
    expect(readdirSync(join(dir, "mixed", "episodes")).some((n) => n.startsWith("."))).toBe(false);
  }, 300_000);

  it("plays public teams natively too, and every Episode of that run is private", async () => {
    const from = pool.teams.length - 3;
    const public_teams = { path: "unread", snapshot_hash: "a".repeat(64), share_permille: 500 };
    const mixed: TrainingPool = { ...pool, known_synthetic: new Set(pool.hashes.slice(0, from)) as unknown as TrainingPool["known_synthetic"], private: [{ source: "public", snapshot_hash: public_teams.snapshot_hash, count: 3, share_permille: 500, holdout: [false, false, false] }] };
    const played = await playEntries(opts("public", { config: { ...config, public_teams }, pool: mixed, routed_policy_id: ROUTED, native: { route: (entries) => new Set(entries.map((e) => e.game)), play: nativePlay, writers: 2 } }));
    expect(new Set(played.map((e) => e.row.engine))).toEqual(new Set(["native"]));
    const plan = planGeneration({ ...config, public_teams }, 1, poolShape(mixed));
    expect(plan.some((e) => e.teams.p1 >= from || e.teams.p2 >= from)).toBe(true);
    const written = stored(played).map((hash) => JSON.parse(readFileSync(join(dir, "public", "episodes", `${hash}.json`), "utf8")) as { data_class: string; provenance: { collection: object } });
    expect(written.length).toBeGreaterThan(0);
    for (const episode of written) {
      expect(episode.data_class).toBe("private");
      expect(episode.provenance.collection).toMatchObject({ class_floor: "private" });
    }
  }, 300_000);

  it("refuses a seam without the spilled path, a route outside this process's games, and a routed id the generation lacks", async () => {
    const native = { route: () => new Set<number>(), play: nativePlay, writers: 1 };
    const { episodes_dir: _drop, ...spill } = opts("a");
    await expect(playEntries({ ...spill, routed_policy_id: ROUTED, native })).rejects.toThrow(/episodes_dir/);
    await expect(playEntries({ ...opts("a2", { routed_policy_id: ROUTED, native }), episodes_dir: join(dir, "a2", "elsewhere") })).rejects.toThrow(/episodes_dir/);
    await expect(playEntries(opts("b", { routed_policy_id: ROUTED, native: { ...native, route: () => new Set([9999]) } }))).rejects.toThrow(/route names a game/);
    await expect(playEntries(opts("c", { native }))).rejects.toThrow(/routed_policy_id/);
  });

  it("fails the generation, and leaves no Episode of the native games behind, when the backend fails partway", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    async function* dying(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
      let n = 0;
      for await (const record of nativePlay(entries)) {
        if (n++ === 1) throw new Error("backend down");
        yield record;
      }
    }
    const change = { routed_policy_id: ROUTED, native: { route: () => all, play: dying, writers: 1 } };
    await expect(playEntries(opts("dead", change))).rejects.toThrow("backend down");
    expect(existsSync(join(dir, "dead", "episodes"))).toBe(false);
  }, 300_000);

  it("refuses search labels with the seam (candidate features are played: test/native-features.test.ts; opponent sheets: the team-dataset package)", async () => {
    const native = { route: () => new Set<number>(), play: nativePlay, writers: 1 };
    const base = { routed_policy_id: ROUTED, native };
    await expect(playEntries(opts("l", { ...base, labels: {} as never }))).rejects.toThrow(/search labels/);
  });

  it("plays a sheet_regimes generation's games natively, each under its own format's manifest", async () => {
    const OPEN = ACTIVE_OPEN_FORMAT;
    const regimes = readTrainingRunConfig({ ...(sample("tiny") as object), sheet_regimes: { open_format: OPEN, closed_share_ppm: 500_000, open_only_generations: 1, closed_sheet_source: "revealed-only/1" } });
    const plan = planGeneration(regimes, 2, poolShape(pool));
    expect(new Set(plan.map((e) => e.format_id))).toEqual(new Set([GOLDEN_FORMAT, OPEN]));
    async function* byFormat(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
      for (const entry of entries) {
        const record = await runBattle({ engine, formatId: entry.format_id as string, seed: entry.seed, teams: { p1: pool.teams[entry.teams.p1] as never, p2: pool.teams[entry.teams.p2] as never }, actors: { p1: firstLegal, p2: firstLegal }, maxTurns: regimes.generation.max_turns });
        yield {
          plan_index: entry.game,
          seed: record.seed,
          attempt: 1,
          ledger_hash: "0".repeat(64),
          team_indices: { p1: entry.teams.p1, p2: entry.teams.p2 },
          channels: structuredClone(record.channels),
          team_hashes: { ...record.team_hashes },
          request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) },
          choices: structuredClone(record.choices),
          decisions: [],
          winner: record.winner,
          turns: record.turns,
        };
      }
    }
    const all = new Set(plan.map((e) => e.game));
    const played = await playEntries(opts("regimes", { config: regimes, generation: 2, routed_policy_id: ROUTED, native: { route: () => all, play: byFormat, writers: 1 } }));
    expect(played.map((e) => e.row.engine)).toEqual(played.map(() => "native"));
    for (const entry of played) {
      const format = plan[entry.game]?.format_id;
      for (const ref of entry.stored ?? []) {
        const episode = JSON.parse(readFileSync(join(dir, "regimes", "episodes", `${ref.hash}.json`), "utf8")) as { provenance: { manifest: { format_id: string } } };
        expect(episode.provenance.manifest.format_id).toBe(format);
      }
    }
  }, 300_000);

  it("refuses an unknown or repeated game from the backend", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    const make = (bad: (r: NativeGameRecord) => NativeGameRecord[]) =>
      async function* (entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
        for await (const record of nativePlay(entries.slice(0, 1))) for (const r of bad(record)) yield r;
      };
    for (const [name, bad] of [["unknown", (r: NativeGameRecord) => [{ ...r, plan_index: 99999 }]], ["twice", (r: NativeGameRecord) => [r, r]]] as const) {
      const change = { routed_policy_id: ROUTED, native: { route: () => all, play: make(bad), writers: 1 } };
      await expect(playEntries(opts(`bad-${name}`, change))).rejects.toThrow(/did not ask it to play, or returned it twice/);
      expect(existsSync(join(dir, `bad-${name}`, "episodes"))).toBe(false);
    }
  }, 300_000);

  it("fails and leaves no native Episode when the backend returns fewer games than routed without throwing", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    async function* short(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord> {
      yield* nativePlay(entries.slice(0, 2));
    }
    const change = { routed_policy_id: ROUTED, native: { route: () => all, play: short, writers: 1 } };
    await expect(playEntries(opts("short", change))).rejects.toThrow(/played 2 of the/);
    expect(existsSync(join(dir, "short", "episodes"))).toBe(false);
  }, 300_000);
});

describe("the state counts of a native game's feature rows", () => {
  it("are in the game's row, played or forfeited, and in no row of a game that has none", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const [counted, lost] = plan.map((e) => e.game) as [number, number];
    const feature_state = { rows: 5, unpriced: { transformed: 2 } };
    async function* play(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord | import("../src/index.ts").NativeForfeit> {
      for (const entry of entries) {
        if (entry.game === lost) yield { plan_index: lost, loser: "p1", winner: "p2", cause: "crash", request_seq: 1, detail: "x", turns: 1, feature_state };
        else for await (const record of nativePlay([entry])) yield entry.game === counted ? { ...record, feature_state } : record;
      }
    }
    const played = await playEntries(opts("state-counts", { routed_policy_id: ROUTED, native: { route: () => new Set(plan.map((e) => e.game)), play, writers: 2 } }));
    for (const { game, row } of played) expect((row as { feature_state?: unknown }).feature_state).toEqual(game === counted || game === lost ? feature_state : undefined);
  }, 300_000);
});

describe("a native game the backend skipped for a reader capacity refusal", () => {
  /** The backend plays every routed game but the ones named, which it says it skipped. */
  const skipping = (skip: ReadonlySet<number>, cause: NativeSkip["skipped"] = "reader_capacity") =>
    async function* (entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord | NativeSkip> {
      for (const entry of entries) {
        if (skip.has(entry.game)) yield { plan_index: entry.game, skipped: cause };
        else yield* nativePlay([entry]);
      }
    };

  it("is listed as skipped, with no Episode, no winner and no turns, and every other game is as in a run that played them all", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    const target = (plan[1] as GamePlan).game;
    const route = { route: () => all, writers: 2 };
    const played = await playEntries(opts("skipped", { routed_policy_id: ROUTED, native: { ...route, play: skipping(new Set([target])) } }));
    const whole = await playEntries(opts("not-skipped", { routed_policy_id: ROUTED, native: { ...route, play: nativePlay } }));
    expect(played.map((e) => e.game)).toEqual(plan.map((e) => e.game));
    const skipped = played.find((e) => e.game === target);
    expect(skipped?.row).toMatchObject({ game: target, outcome: "skipped", winner: null, turns: 0, engine: "native" });
    expect(skipped?.stored).toEqual([]);
    expect(played.filter((e) => e.game !== target)).toEqual(whole.filter((e) => e.game !== target));
    const files = readdirSync(join(dir, "skipped", "episodes")).filter((n) => n.endsWith(".json")).map((n) => n.replace(".json", "")).sort();
    expect(files).toEqual(stored(played));
    expect(skipped?.row).not.toHaveProperty("skip_cause");
    // the same game skipped because the engine refused a listed choice: its row says so, and nothing else changes
    const refused = await playEntries(opts("refused", { routed_policy_id: ROUTED, native: { ...route, play: skipping(new Set([target]), "refused_choice") } }));
    expect(refused.find((e) => e.game === target)?.row).toEqual({ ...skipped?.row, skip_cause: "refused_choice" });
    expect(refused.filter((e) => e.game !== target)).toEqual(whole.filter((e) => e.game !== target));
  }, 300_000);

  it("is held to the cap: one game in a hundred, at least one; a second skip in a small generation fails it and leaves no Episode", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    const two = new Set([(plan[0] as GamePlan).game, (plan[1] as GamePlan).game]);
    await expect(playEntries(opts("over-cap", { routed_policy_id: ROUTED, native: { route: () => all, play: skipping(two), writers: 2 } }))).rejects.toThrow(/more games than the attempt's cap/);
    expect(existsSync(join(dir, "over-cap", "episodes"))).toBe(false);
  }, 300_000);

  it("is held to the cap of the whole generation when this process plays a part of it", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    const two = new Set([(plan[0] as GamePlan).game, (plan[1] as GamePlan).game]);
    const native = { route: () => all, play: skipping(two), writers: 2 };
    const played = await playEntries(opts("whole-cap", { routed_policy_id: ROUTED, native, skips_of: { planned: 200, native: 101 } }));
    expect(played.filter((e) => e.row.outcome === "skipped")).toHaveLength(2);
    await expect(playEntries(opts("native-cap", { routed_policy_id: ROUTED, native, skips_of: { planned: 200, native: 100 } }))).rejects.toThrow(/more games than the attempt's cap/);
    await expect(playEntries(opts("planned-cap", { routed_policy_id: ROUTED, native, skips_of: { planned: 100, native: 101 } }))).rejects.toThrow("2 games were skipped, over the generation's cap of 1");
  }, 300_000);

  it("of a damage-aware game still counts as a game of that baseline, so the run record stays whole", async () => {
    const raw = sample("tiny") as { generation: Record<string, unknown> };
    const withDamage = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, baseline_games: [{ actor: "damage-aware", policy_id: "damage-aware@v3", games: 2 }] } });
    const plan = planGeneration(withDamage, 1, poolShape(pool));
    const target = (plan.find((e) => e.opponent !== "self") as GamePlan).game;
    const zeros = { decisions: 0, preview_decisions: 0, scored_decisions: 0, queries: 0, probe_runs: 0, unsupported_queries: 0, reader_fallbacks: 0, assumed_set_fallbacks: 0, epsilon_plays: 0, probe_refusals: 0 };
    const native = { route: () => new Set(plan.map((e) => e.game)), play: skipping(new Set([target])), writers: 2, seat_counts: (game: number) => (game === target ? undefined : zeros) };
    const played = await playEntries({ ...opts("skipped-da", { routed_policy_id: ROUTED, native }), config: withDamage });
    expect(played.find((e) => e.game === target)).toMatchObject({ row: { outcome: "skipped" }, baseline: { policy_id: "damage-aware@v3", counts: zeros } });
    const record = await buildLeagueRunRecord({ config: withDamage, generation: 1, pair_policy_id: POLICY, plan, games: played.map((e) => e.row), baseline_reports: played.flatMap((e) => (e.baseline === undefined ? [] : [e.baseline])) });
    expect(record.baselines?.[0]?.games).toBe(2);
    expect(record.reader_capacity_skips).toBe(1);
  }, 300_000);

  it("is neither played twice nor also given a record", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const all = new Set(plan.map((e) => e.game));
    async function* both(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord | NativeSkip> {
      for (const entry of entries.slice(0, 1)) {
        yield { plan_index: entry.game, skipped: "reader_capacity" };
        yield* nativePlay([entry]);
      }
    }
    await expect(playEntries(opts("both", { routed_policy_id: ROUTED, native: { route: () => all, play: both, writers: 1 } }))).rejects.toThrow(/did not ask it to play, or returned it twice/);
  }, 300_000);
});

describe("a native game against the damage-aware seat", () => {
  const raw = sample("tiny") as { generation: Record<string, unknown> };
  const dConfig = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, baseline_games: [{ actor: "damage-aware", policy_id: "damage-aware@v3", games: 2 }] } });
  const COUNTS = { decisions: 7, preview_decisions: 2, scored_decisions: 5, queries: 9, probe_runs: 4, unsupported_queries: 0, reader_fallbacks: 1, assumed_set_fallbacks: 0, epsilon_plays: 0, probe_refusals: 3 };
  const dOpts = (name: string, change: Partial<GenerationOptions>): GenerationOptions => ({ ...opts(name, { routed_policy_id: ROUTED }), config: dConfig, ...change });
  const everything = (entries: readonly { game: number }[]): ReadonlySet<number> => new Set(entries.map((e) => e.game));

  it("lists the game in the run's baselines with the counts the host reported, so the record names every damage-aware game whichever engine played it", async () => {
    const plan = planGeneration(dConfig, 1, poolShape(pool));
    const dGames = plan.filter((e) => e.opponent !== "self");
    const played = await playEntries(dOpts("da", { native: { route: everything, play: nativePlay, writers: 2, seat_counts: () => COUNTS } }));
    const withBaseline = played.filter((e) => e.baseline !== undefined);
    expect(withBaseline.map((e) => e.game)).toEqual(dGames.map((e) => e.game));
    expect(withBaseline[0]?.baseline).toMatchObject({ policy_id: "damage-aware@v3", counts: COUNTS });
    expect(played.filter((e) => e.baseline === undefined).every((e) => !dGames.some((d) => d.game === e.game))).toBe(true);
  }, 300_000);

  it("keeps a forfeited game's report, refuses a damage-aware game the host reported nothing for, and a count that is not a whole number", async () => {
    const plan = planGeneration(dConfig, 1, poolShape(pool));
    const first = plan.find((e) => e.opponent !== "self") as GamePlan;
    async function* forfeit(entries: readonly GamePlan[]): AsyncGenerator<NativeGameRecord | import("../src/index.ts").NativeForfeit> {
      for (const entry of entries) {
        if (entry.game === first.game) yield { plan_index: entry.game, loser: "p1", winner: "p2", cause: "crash", request_seq: 1, detail: "x", turns: 1 };
        else yield* nativePlay([entry]);
      }
    }
    const lost = await playEntries(dOpts("da-forfeit", { native: { route: everything, play: forfeit, writers: 2, seat_counts: () => COUNTS } }));
    expect(lost.find((e) => e.game === first.game)?.baseline?.counts).toEqual(COUNTS);
    await expect(playEntries(dOpts("da-none", { native: { route: everything, play: nativePlay, writers: 2, seat_counts: () => undefined } }))).rejects.toThrow(/reported no damage-aware seat/);
    const { decisions: _d, ...short } = COUNTS;
    await expect(playEntries(dOpts("da-bad", { native: { route: everything, play: nativePlay, writers: 2, seat_counts: () => short } }))).rejects.toThrow(/whole number for decisions/);
    const plain = await playEntries(dOpts("da-plain", { native: { route: everything, play: nativePlay, writers: 2 } }));
    expect(plain.every((e) => e.baseline === undefined)).toBe(true);
  }, 300_000);
});

describe("a game on Showdown the encoder has no place for", () => {
  /** A worker that refuses every query of the first `most` battle names that ask it (each seat of a game has its own). */
  const refusing = (most: number, error: Error): ReturnType<typeof client> => {
    const inner = client();
    const refused = new Set<string>();
    return {
      ...inner,
      ask(battle, query) {
        if (refused.has(battle) || refused.size < most) {
          refused.add(battle);
          return Promise.reject(error);
        }
        return inner.ask(battle, query);
      },
    };
  };
  const full = new EncoderCapacityError("the worker refused the query: EncodingError: a Pokemon shows 9 moves, more than max_moves");

  it.each([false, true])("is skipped alone and named in the log, and the others are as in a run without it (batch seam %s)", async (batch_seam) => {
    const written: string[] = [];
    const spy = vi.spyOn(process.stderr, "write").mockImplementation((text) => (written.push(String(text)), true));
    let played: Awaited<ReturnType<typeof playEntries>>;
    try {
      played = await playEntries(opts(`full-${batch_seam}`, { batch_seam, client: refusing(1, full) }));
    } finally {
      spy.mockRestore();
    }
    const whole = await playEntries(opts(`whole-${batch_seam}`, { batch_seam }));
    const skipped = played.filter((e) => e.row.outcome === "skipped");
    expect(skipped).toHaveLength(1);
    const { game } = skipped[0] as (typeof skipped)[number];
    expect(skipped[0]).toMatchObject({ row: { game, winner: null, turns: 0 }, episodes: [], stored: [] });
    expect(played.filter((e) => e.game !== game)).toEqual(whole.filter((e) => e.game !== game));
    expect(written.filter((line) => line.includes(`game ${game} `) && line.includes("skipped: reader_capacity: ") && line.includes("shows 9 moves"))).toHaveLength(1);
  }, 300_000);

  it("shares the cap with the native games: one on each engine is one too many in a small generation", async () => {
    const plan = planGeneration(config, 1, poolShape(pool));
    const first = (plan[0] as GamePlan).game;
    async function* skip(): AsyncGenerator<NativeSkip> {
      yield await Promise.resolve({ plan_index: first, skipped: "reader_capacity" as const });
    }
    const native = { route: () => new Set([first]), play: skip, writers: 1 };
    await expect(playEntries(opts("both-engines", { routed_policy_id: ROUTED, client: refusing(1, full), native }))).rejects.toThrow("2 games were skipped, over the generation's cap of 1");
    expect(existsSync(join(dir, "both-engines", "episodes"))).toBe(false);
    await expect(playEntries(opts("two-on-showdown", { client: refusing(4, full) }))).rejects.toThrow("2 games were skipped, over the generation's cap of 1");
  }, 300_000);

  it("is counted over the whole generation where the shares are joined, however many processes played them", async () => {
    expect([skipCap(768), skipCap(2304)]).toEqual([8, 24]);
    const share = (index: number): GenerationOptions => ({ ...opts(`share-${index}`, { client: refusing(1, full) }), shard: { index, of: 2 } });
    const other = await playEntries(share(1), { index: 1, of: 2 });
    const mine = await playEntries(share(0), { index: 0, of: 2 });
    for (const entries of [mine, other]) expect(entries.filter((e) => e.row.outcome === "skipped")).toHaveLength(1); // each is within its own cap
    await expect(playGeneration({ ...share(0), others: Promise.resolve(other) })).rejects.toThrow("2 games were skipped, over the generation's cap of 1");
  }, 300_000);

  it("is the only refusal that is: any other harness fault still ends the generation", async () => {
    await expect(playEntries(opts("broken", { client: refusing(1, new PolicyProtocolError("the worker refused the query: EncodingError: x")) }))).rejects.toThrow(/policy_protocol/);
  }, 300_000);
});
