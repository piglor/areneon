// Native seats with candidate features (M-B PB, #1539): the pair's seats of a natively played game attach candidate rows to their queries as a
// Showdown game's do, through a seam of one game, and the game leaves the play-time rows sidecar of every own Episode. The pinned Showdown stands
// in for the native engine (a stand-in `play` that builds its games from `tools.actors`), as in `league-generation-native.test.ts`.
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { actorRule } from "../src/actor-rule.ts";
import { type FeatureConfigs } from "../src/candidate-features.ts";
import { batchRunnerOf } from "../src/candidate-features.ts";
import { type Json, jcs } from "../src/canonical-json.ts";
import { decisionObservations } from "../src/episode-io.ts";
import { type Engine, type HeldRecord, loadEngine, type NativeGameRecord, type PokemonSet, type PolicyClient } from "../src/index.ts";
import { configuredSetHash } from "../src/feature-build.ts";
import { compareSidecarRows, readFeatureRows } from "../src/feature-recompute.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { type GamePlan, type GenerationOptions, type NativeKept, type NativeTools, featureSetup, planGeneration, playEntries, poolShape, trainingTeamPool, type TrainingPool } from "../src/league-generation.ts";
import { type AssumedSet } from "../src/damage-aware-assumed-set.ts";
import { runBattle } from "../src/runner.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { exportPaste } from "../src/teams.ts";
import { teamHash } from "../src/team-class.ts";
import { episodeFeatureRows, writeStoredTrainingStream } from "../src/training-loader.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";
import type { PublicMon } from "@areneon/public-state";
import { mutated } from "./damage-aware-invariance-support.ts";
import { toId } from "./damage-aware-support.ts";
import { activeFormatSample } from "../src/active-sample.ts";

// The post-game pass only notes what it was given here: every rows file this test finds was left by the game itself.
const given = vi.hoisted(() => [] as string[][]);
vi.mock("../src/feature-recompute.ts", async (original) => ({ ...(await original<typeof import("../src/feature-recompute.ts")>()), writeFeatureRows: (_context: unknown, episodes: readonly { hash: string }[]) => (given.push(episodes.map(({ hash }) => hash)), Promise.resolve(0)) }));

const engine: Engine = loadEngine();
const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown>; model: { encoder: { options?: unknown } } };
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
const SET = "probe-damage/1";

/** The tiny config with `games` self-play games, one random-legal baseline game when `baseline`, and the candidate feature set the checkout computes. */
function featured(games: number, baseline: boolean) {
  const raw = structuredClone(tiny);
  raw.generation = { ...raw.generation, games, baseline_games: baseline ? [{ actor: "random-legal", policy_id: "random-legal@tiny", games: 1 }] : [] };
  const set = (hash: string): void => void (raw.model.encoder.options = { candidate_features: { feature_set: SET, feature_set_hash: hash } });
  set("0".repeat(64));
  let hash = "";
  try {
    featureSetup(engine, readTrainingRunConfig(raw));
  } catch (error) {
    hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
  }
  set(hash);
  const config = readTrainingRunConfig(raw);
  return { config, hash, configs: (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs };
}

function client(hash: string): PolicyClient & { beginGame: () => Promise<void>; featureSet: { feature_set: string; feature_set_hash: string } } {
  return {
    beginGame: () => Promise.resolve(),
    featureSet: { feature_set: SET, feature_set_hash: hash },
    ask(_battle, query) {
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const });
    },
  };
}

let dir: string;
beforeAll(() => void (dir = mkdtempSync(join(tmpdir(), "areneon-native-features-"))));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

interface Played {
  entries: Awaited<ReturnType<typeof playEntries>>;
  kept: Map<number, NativeKept>;
  records: Map<number, NativeGameRecord>;
  out: string;
}

/** Play every game of the plan on the stand-in native engine (the pair's seats are `tools.actors`'), with the generation options `change`. */
async function play(name: string, base: ReturnType<typeof featured>, pool: TrainingPool, change: Partial<GenerationOptions> = {}, lose: (game: number, rows: NativeKept) => void = () => undefined, on_written: () => void = () => undefined, held = false): Promise<Played> {
  const out = join(dir, name);
  mkdirSync(join(out, "episodes"), { recursive: true });
  const kept = new Map<number, NativeKept>();
  const records = new Map<number, NativeGameRecord>();
  async function* standIn(entries: readonly GamePlan[], tools: NativeTools): AsyncGenerator<NativeGameRecord | HeldRecord> {
    // The generation asks `finish` for the rows of each game; this keeps a copy for the assertions.
    const finish = tools.finish;
    tools.finish = (game) => {
      const found = finish(game);
      lose(game, found);
      kept.set(game, found);
      return found;
    };
    for (const entry of entries) {
      const actors = await tools.actors(entry);
      const record = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: entry.seed, teams: { p1: pool.teams[entry.teams.p1] as PokemonSet[], p2: pool.teams[entry.teams.p2] as PokemonSet[] }, actors, maxTurns: base.config.generation.max_turns });
      const made: NativeGameRecord = {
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
      expect(record.forfeit).toBeUndefined(); // a forfeit has no Episode: nothing here plays one
      records.set(entry.game, made);
      yield held ? { plan_index: made.plan_index, seed: made.seed, attempt: 1, ledger_hash: made.ledger_hash, team_indices: made.team_indices, winner: made.winner, turns: made.turns, decided: 0, whole: () => made } : made;
    }
  }
  const entries = await playEntries({
    engine,
    config: base.config,
    generation: 1,
    policy_id: POLICY,
    routed_policy_id: ROUTED,
    client: client(base.hash),
    pool,
    episodes_dir: join(out, "episodes"),
    features: base.configs,
    features_dir: join(out, "rows"),
    native: { route: (plan) => new Set(plan.map((e) => e.game)), play: standIn, writers: 1, on_written },
    ...change,
  });
  return { entries, kept, records, out };
}

describe("a native game with candidate features", () => {
  const base = featured(2, true);
  let pool: TrainingPool;
  beforeAll(() => void (pool = trainingTeamPool(engine, base.config.generation.excluded_abilities)));

  it("leaves a play-time rows sidecar per own Episode that is byte-equal to the post-game recompute, and none for the baseline seat", async () => {
    const stats: { builds: number; rounds: number; queries: number; queries_per_round: Record<string, number> }[] = [];
    let batches = 0;
    const probe_batch: NonNullable<GenerationOptions["probe_batch"]> = (e, configs) => {
      const real = batchRunnerOf(e, configs);
      return { configs: real.configs, batch: (queries) => (batches++, real.batch(queries)) };
    };
    const played = await play("sidecar", base, pool, { probe_batch, on_seam_stats: (s) => void stats.push(s) });
    const refs = played.entries.flatMap((entry) => entry.stored ?? []);
    const own = refs.filter((ref) => ref.behaviour_policy_id === POLICY);
    expect(refs.length).toBeGreaterThan(own.length); // the random-legal baseline's seat is stored too
    const rowsDir = join(played.out, "rows");
    expect(readdirSync(rowsDir).sort()).toEqual(own.map(({ hash }) => `${hash}.rows.json`).sort());
    const setHash = configuredSetHash(engine, base.configs);
    const reader = readFeatureRows(engine, base.configs, rowsDir);
    let withRows = 0;
    for (const { hash } of own) {
      const episode = JSON.parse(readFileSync(join(played.out, "episodes", `${hash}.json`), "utf8"));
      const seqs = (await decisionObservations(episode)).map((o) => o.identity.request_seq);
      const sidecar = reader(hash, seqs);
      expect(sidecar).toBeDefined();
      const recomputed = await episodeFeatureRows(episode, hash, { engine, configs: base.configs });
      expect(jcs(sidecar as unknown as Json)).toBe(jcs(recomputed as unknown as Json));
      expect(readFileSync(join(rowsDir, `${hash}.rows.json`), "utf8")).toBe(jcs({ episode_hash: hash, feature_set_hash: setHash, request_seqs: seqs, rows: recomputed } as unknown as Json));
      withRows += (sidecar ?? []).filter((row) => row.rows.length > 0).length;
    }
    expect(withRows).toBeGreaterThan(0);
    // The configured probe answered, each game through a seam of its own: its two seats' queries of a round were one batch.
    expect(batches).toBeGreaterThan(0);
    expect(stats.length).toBe(played.records.size);
    expect(stats.reduce((n, s) => n + s.builds, 0)).toBeGreaterThan(0);
    expect(stats.some((s) => Object.keys(s.queries_per_round).some((size) => Number(size) >= 2))).toBe(true);
  }, 600_000);

  it("gives the post-game pass only the Episodes whose rows file the game did not leave", async () => {
    given.length = 0;
    const whole = await play("no-gap", base, pool);
    expect(given).toEqual([[]]);
    // A game that lost the rows of one decision leaves no file for that seat: its Episode, and only that one, is built after the game.
    const gap = await play("gap", base, pool, {}, (game, rows) => void (game === 0 && rows.p1 !== undefined && (rows.p1 as Map<number, unknown>).delete([...rows.p1.keys()][0] as number)));
    const own = (played: Played): string[] => played.entries.flatMap((entry) => entry.stored ?? []).filter((ref) => ref.behaviour_policy_id === POLICY).map(({ hash }) => hash);
    expect(own(gap).sort()).toEqual(own(whole).sort());
    expect(given[1]).toHaveLength(1);
    const left = readdirSync(join(gap.out, "rows")).map((name) => name.replace(".rows.json", ""));
    expect([...left, ...(given[1] as string[])].sort()).toEqual(own(gap).sort());
  }, 600_000);

  it("trusts no rows file that goes missing or is cut short after the writer closed it: the readers take it for absent and the stream is the same", async () => {
    given.length = 0;
    const damaged: string[] = [];
    const played = await play("damaged", base, pool, {}, undefined, () => {
      const at = join(dir, "damaged", "rows");
      const [gone, cut] = readdirSync(at).sort() as [string, string];
      rmSync(join(at, gone));
      const text = readFileSync(join(at, cut), "utf8");
      writeFileSync(join(at, cut), text.slice(0, text.length / 2));
      damaged.push(gone, cut);
    });
    expect(damaged).toHaveLength(2);
    expect(given).toEqual([[]]); // the writer closed them all, so the pass after the games is given none
    const episodes = played.entries.flatMap((entry) => entry.stored ?? []).filter((ref) => ref.behaviour_policy_id === POLICY).map(({ hash }) => ({ hash, path: join(played.out, "episodes", `${hash}.json`) }));
    const rows = join(played.out, "rows");
    // The check reads the disk: the two are counted as having no usable file, and every other one is compared.
    const report = await compareSidecarRows({ engine, configs: base.configs, known_synthetic: pool.known_synthetic }, episodes, rows);
    expect(report).toMatchObject({ episodes: episodes.length, without_sidecar: 2, differences: [] });
    expect(report.rows).toBeGreaterThan(0);
    const stream = async (name: string, precomputed?: ReturnType<typeof readFeatureRows>): Promise<string> => {
      const path = join(played.out, name);
      await writeStoredTrainingStream({ episodes, evaluation_manifests: [], known_synthetic: pool.known_synthetic, behaviour_policy_id: POLICY, features: { engine, configs: base.configs, ...(precomputed === undefined ? {} : { precomputed }) } }, { path });
      return readFileSync(path, "utf8");
    };
    expect(await stream("with-files.jsonl", readFeatureRows(engine, base.configs, rows))).toBe(await stream("without.jsonl"));
  }, 600_000);

  it("keeps the rows to the pair's own seats and hands them over once per game", async () => {
    const played = await play("kept", base, pool);
    for (const [game, rows] of played.kept) {
      const record = played.records.get(game) as NativeGameRecord;
      const selfPlay = Object.keys(rows).length === 2;
      expect(selfPlay || Object.keys(rows).length === 1).toBe(true); // a baseline game has one pair seat
      for (const seat of Object.keys(rows) as ("p1" | "p2")[]) {
        const seqs = [...(rows[seat] ?? []).keys()];
        // every row belongs to a request the seat answered
        expect(seqs.every((seq) => record.choices.some((c) => c.player === seat && c.request_seq === seq))).toBe(true);
      }
    }
  }, 600_000);

  it("recomputes at the stream instead when there is no rows directory", async () => {
    const played = await play("norows", base, pool, { features_dir: undefined });
    expect(readdirSync(join(played.out)).includes("rows")).toBe(false);
    for (const rows of played.kept.values()) for (const seat of Object.values(rows)) expect(seat.size).toBe(0);
  }, 600_000);

  it("refuses a record that another thread holds when its rows were made here, and writes the same Episodes from one without rows", async () => {
    const change = { features_dir: undefined };
    const held = await play("held", base, pool, change, undefined, undefined, true);
    const own = await play("own", base, pool, change);
    expect(held.entries).toEqual(own.entries);
    for (const name of readdirSync(join(own.out, "episodes"))) expect(readFileSync(join(held.out, "episodes", name), "utf8")).toBe(readFileSync(join(own.out, "episodes", name), "utf8"));
    await expect(play("held-rows", base, pool, {}, undefined, undefined, true)).rejects.toThrow("is held by the thread that writes it");
  }, 600_000);

  it("still refuses search labels with the seam", async () => {
    const native = { route: () => new Set<number>(), play: async function* () {}, writers: 1 };
    const common = { engine, config: base.config, generation: 1, policy_id: POLICY, routed_policy_id: ROUTED, client: client(base.hash), pool, episodes_dir: join(dir, "refuse", "episodes"), native };
    mkdirSync(join(dir, "refuse", "episodes"), { recursive: true });
    await expect(playEntries({ ...common, labels: {} as never })).rejects.toThrow(/search labels/);
  });
});

// The player-perspective invariance and the canary of ADR-022 section 3 at the native seat: p2 holds a team that differs only in what p1 cannot see
// (nature, Stat Points, items, moves 2 to 4), so the rows p1's native seat attached are byte-equal at every request whose channel is equal.
describe("hidden information never reaches the native seat's features", () => {
  const base = featured(1, false);
  const pool = trainingTeamPool(engine, base.config.generation.excluded_abilities);

  /** The pool with the team p2 of the plan's game plays swapped for `team` (the same species, so the visible play stays alike). */
  function swapped(plan: GamePlan, team: PokemonSet[]): TrainingPool {
    const teams = pool.teams.map((each, index) => (index === plan.teams.p2 ? team : each));
    const hashes = teams.map((each) => teamHash(each));
    return { teams, hashes, known_synthetic: new Set(hashes) };
  }

  /** The seat's channel up to (and including) each of its request lines, by request number. */
  const prefixes = (lines: readonly string[]): Map<number, string> => {
    const out = new Map<number, string>();
    let seq = 0;
    for (const [i, line] of lines.entries()) if (line.startsWith("|request|")) out.set(++seq, lines.slice(0, i + 1).join("\n"));
    return out;
  };

  /** What the real opponent holds, as a baseline handed the real team would build it: the negative control's leak. */
  const cheating = (real: PokemonSet[]) => (mon: PublicMon): AssumedSet => {
    const set = structuredClone([...real, ...pool.teams.flat()].find((s) => [mon.species, mon.base_species].includes(toId(s.species)))) as PokemonSet;
    return { set, paste: exportPaste(engine, [structuredClone(set)]), revealed_moves: set.moves.map(toId), filler_moves: [], unplaceable_moves: [], shown_hp_percent: mon.fainted ? 0 : mon.hp_num, mega: mon.mega };
  };

  async function both(name: string, features: (real: PokemonSet[]) => FeatureConfigs) {
    // The plan's one game, and the pool each run plays it in.
    const plan = (planGeneration(base.config, 1, poolShape(pool)) as GamePlan[])[0] as GamePlan;
    const real = pool.teams[plan.teams.p2] as PokemonSet[];
    const other = mutated(real);
    expect(JSON.stringify(other)).not.toBe(JSON.stringify(real));
    const a = await play(`${name}-a`, { ...base, configs: features(real) }, pool);
    const b = await play(`${name}-b`, { ...base, configs: features(other) }, swapped(plan, other));
    const [pa, pb] = [prefixes((a.records.get(plan.game) as NativeGameRecord).channels[plan.policy_seat === "p2" ? "p2" : "p1"]), prefixes((b.records.get(plan.game) as NativeGameRecord).channels[plan.policy_seat === "p2" ? "p2" : "p1"])];
    const seat = plan.policy_seat === "p2" ? "p2" : "p1";
    const rowsA = a.kept.get(plan.game)?.[seat] as ReadonlyMap<number, unknown>;
    const rowsB = b.kept.get(plan.game)?.[seat] as ReadonlyMap<number, unknown>;
    const equal: { seq: number; a: string; b: string }[] = [];
    for (const seq of [...rowsA.keys()].sort((x, y) => x - y)) {
      if (pa.get(seq) === undefined || pa.get(seq) !== pb.get(seq)) break; // the first request whose channel differs ends the equal prefix
      equal.push({ seq, a: jcs(rowsA.get(seq) as Json), b: jcs(rowsB.get(seq) as Json) });
    }
    return { equal, real, other, rowsA, rowsB, channels: { a: pa, b: pb } };
  }

  it("gives byte-identical rows at every request with an equal channel, and the control that is handed the real teams differs", async () => {
    const honest = await both("honest", () => base.configs);
    expect(honest.equal.length).toBeGreaterThanOrEqual(2);
    expect(honest.equal.some((point) => point.a.includes('"computed"'))).toBe(true); // not vacuous: damage rows are there
    for (const point of honest.equal) expect(point.b, `request ${point.seq}`).toBe(point.a);
    // The negative control: the same comparison with an assumed-set builder that reads the real opponent team finds a difference.
    const leaking = await both("leaking", (team) => ({ ...base.configs, assume: cheating(team) }));
    expect(leaking.equal.length).toBeGreaterThanOrEqual(2);
    expect(leaking.equal.some((point) => point.a !== point.b)).toBe(true);
  }, 900_000);

  it("shows no never-public field of the opponent in the bytes of any row the native seat attached", async () => {
    const run = await both("canary", () => base.configs);
    const markers = (team: PokemonSet[], channel: string): string[] =>
      team.flatMap((set) => [set.item, set.nature, ...set.moves.slice(1)]).filter((name) => name !== "" && !channel.toLowerCase().includes(name.toLowerCase())).map((name) => name.toLowerCase());
    let scanned = 0;
    for (const [team, rows, channel] of [[run.real, run.rowsA, run.channels.a], [run.other, run.rowsB, run.channels.b]] as const) {
      for (const [seq, row] of rows) {
        const text = jcs(row as Json).toLowerCase();
        const hidden = markers(team, channel.get(seq) ?? "");
        expect(hidden.length).toBeGreaterThan(0);
        for (const marker of hidden) expect(text.includes(marker), `request ${seq}`).toBe(false);
        scanned += 1;
      }
    }
    expect(scanned).toBeGreaterThanOrEqual(2);
  }, 900_000);
});

