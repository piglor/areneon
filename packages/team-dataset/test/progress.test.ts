// The progress evaluation's play, with an in-process stand-in for the policy worker
// (the real worker is driven by progress.python.test.ts).
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  ACTIVE_OPEN_FORMAT,
  actorRule,
  buildProgressGameRecord,
  committedPlanSeeds,
  DAMAGE_AWARE_POLICY_ID,
  damageAwareSetup,
  guardActor,
  playGame,
  type PlayedGame,
  jcs,
  MechanicsProbeError,
  probeMechanics,
  type Actor,
  type ExtraMode,
  matchSuffix,
  type PolicyClient,
  PolicyProtocolError,
  PROGRESS_BASELINES,
  PROGRESS_MODES,
  progressGameStreams,
  randomPreviewSeed,
  progressPlan,
  playProgress,
  ProgressError,
  type ProgressGameRecord,
  type ProgressOptions,
  progressRecordHash,
  readProgressEvaluationRecordV2,
  readProgressGameRecord,
  readTrainingRunConfig,
  replayActor,
  runBattle,
  omniscientLogHash,
  teamHash,
  writeProgress,
  type Json,
} from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { verifiedDatasetHash } from "../src/dataset-hash.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { datasetValidationPool } from "../src/progress-pool.ts";
import { engine, FORMAT } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const ROOT = new URL("../../..", import.meta.url).pathname;
const SOURCE = join(DATASETS_DIR(FORMAT), "fixtures-v1");
const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as Record<string, unknown>;
// A turn cap that lets games be decided (the tiny sample's cap of 6 turns ends every game as a tie).
const config = readTrainingRunConfig({ ...tiny, generation: { ...(tiny.generation as object), max_turns: 100 }, team_dataset: { path: SOURCE, dataset_hash: verifiedDatasetHash(engine, SOURCE, FORMAT) } });
const pool = datasetValidationPool(engine, config);
const scratch = mkdtempSync(join(tmpdir(), "progress-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const firstLegal: Actor = (request) => actorRule(request.legal as never);

type Client = PolicyClient & { beginGame: () => Promise<void>; asked: number; modes: Set<string>; previews: number; kinds: Set<string>; plays: Set<string> };
/** An in-process worker: the shared actor rule over the query's own candidates. */
function actorClient(fail?: (n: number) => Error | undefined): Client {
  const client: Client = {
    asked: 0,
    previews: 0,
    kinds: new Set(),
    modes: new Set(),
    plays: new Set(),
    beginGame: () => Promise.resolve(),
    ask(_battle, query) {
      client.asked++;
      client.modes.add(query.sampling.kind);
      // the draw `u` differs per request: the kind and the play settings are what is compared
      const { u: _u, ...play } = query.sampling as { kind: string; u?: number };
      client.plays.add(JSON.stringify(play));
      client.kinds.add(query.observation.kind);
      if (query.observation.kind === "preview") client.previews++;
      const error = fail?.(client.asked);
      if (error !== undefined) return Promise.reject(error);
      const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
      const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
      return Promise.resolve({
        schema_version: 1 as const,
        identity: query.identity,
        choice: actorRule({ choices: open, pending }),
        source_policy_id: query.policy_id,
        elapsed_ms: 0,
        deadline_outcome: "in_budget" as const,
      });
    },
  };
  return client;
}

const options = (change: Partial<ProgressOptions> = {}): ProgressOptions => ({
  engine,
  config,
  generation: 1,
  generation_manifest_sha256: "a".repeat(64),
  checkpoints: { preview: "1".repeat(64), battle: "2".repeat(64) },
  policy_ids: { sample: `policy:${"c".repeat(64)}`, argmax: `policy:${"d".repeat(64)}` },
  client: actorClient(),
  pool,
  games: 2,
  record_games: 1,
  training_teams: new Set(),
  league_seeds: new Set(),
  ...change,
});

describe("a run with real teams", () => {
  it("is evaluated on the same generated teams, and all its records are private", async () => {
    const public_teams = { path: "not-read", snapshot_hash: "b".repeat(64), share_permille: 300 };
    const found = await playProgress(options({ config: readTrainingRunConfig({ ...config, public_teams }) }));
    const plain = await playProgress(options());
    expect(found.record).toMatchObject({ schema_version: 3, data_class: "private" });
    expect([...found.game_records.values()].map((game) => [game.schema_version, game.data_class])).toEqual([...plain.game_records.values()].map(() => [2, "private"]));
    expect([...found.game_records.values()].map((game) => game.teams)).toEqual([...plain.game_records.values()].map((game) => game.teams));
    expect(plain.record).toMatchObject({ schema_version: 2, data_class: "synthetic" });
  });
});

describe("progressPlan", () => {
  it("pairs the validation teams disjointly, as many pairs as asked", () => {
    const plan = progressPlan(options({ games: 10 })); // every pair twice: 5 pairs
    expect(plan.pairs).toHaveLength(5);
    const used = plan.pairs.flatMap(([a, b]) => [a.canonical_team_hash, b.canonical_team_hash]);
    expect(new Set(used).size).toBe(10);
    expect(plan.seeds).toEqual([0, 1, 2, 3, 4].map((game) => progressGameStreams(config.seeds.run_key, game).seed));
  });

  it("refuses more games than disjoint pairs, never wrapping round", () => {
    const most = Math.floor(pool.teams.length / 2);
    expect(progressPlan(options({ games: 2 * most })).pairs).toHaveLength(most);
    expect(() => progressPlan(options({ games: 2 * most + 2 }))).toThrow(/disjoint team pairs/);
    expect(() => progressPlan(options({ games: 0 }))).toThrow(/even integer/);
    expect(() => progressPlan(options({ games: 3 }))).toThrow(/even integer/);
    expect(() => progressPlan({ ...options(), anchor_games: 3 })).toThrow(/anchor-games must be an even integer/);
    expect(() => progressPlan({ ...options(), anchor_games: 2 * most + 2 })).toThrow(/disjoint team pairs/);
  });

  it("refuses a pool team the run trained on, and a team not proven synthetic", () => {
    const first = pool.teams[0]?.sets as never;
    expect(() => progressPlan(options({ training_teams: new Set([teamHash(first)]) }))).toThrow(/team-set\.json/);
    const unproven = { ...pool, known_synthetic: new Set<string>() };
    expect(() => progressPlan(options({ pool: unproven }))).toThrow(/not proven synthetic/);
    const twice = { ...pool, teams: [...pool.teams, pool.teams[0] as never] };
    expect(() => progressPlan(options({ pool: twice }))).toThrow(/twice/);
  });

  it("refuses a progress seed that equals a seed of a committed plan", () => {
    const seed = progressGameStreams(config.seeds.run_key, 1).seed; // pair 1 needs 4 games
    expect(() => progressPlan(options({ games: 4, league_seeds: new Set([seed]) }))).toThrow(/equals a seed of a committed plan/);
    // A seed beyond the pairs asked for is not in play, so it is not refused.
    expect(progressPlan(options({ games: 2, league_seeds: new Set([seed]) })).seeds).toHaveLength(1);
  });
});

describe("playProgress", () => {
  it("plays four matches on one plan, both modes against both baselines, and records the first games", async () => {
    const client = actorClient();
    const result = await playProgress(options({ client }));
    const { record } = result;
    expect(record.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "random-legal-argmax", "random-legal-sample"]);
    expect(PROGRESS_BASELINES.length * PROGRESS_MODES.length).toBe(4);
    expect(record.games).toHaveLength(8);
    expect(record.plan).toMatchObject({ games_per_match: 2, recorded_games_per_match: 1, max_turns: config.generation.max_turns });
    expect(record.schema_version).toBe(2);
    expect(record.teams).toEqual({ dataset_hash: config.team_dataset?.dataset_hash, split: "validation", pairs_used: 1 });
    // Every match plays the same pair twice; the candidate sits on p1 for an even game and p2 for an odd one.
    for (const match of record.matches) {
      const rows = record.games.filter((row) => row.match_id === match.match_id);
      expect(rows.map((row) => [row.pair, row.candidate_seat])).toEqual([[0, "p1"], [0, "p2"]]);
      expect(match.game_record_hashes).toHaveLength(1);
    }
    expect([...result.game_records.keys()].sort()).toEqual(record.matches.map((m) => `${m.match_id}-0.json`));
    expect(client.modes).toEqual(new Set(["sample", "argmax"]));
    expect(Object.keys(result.wall_ms)).toHaveLength(4);
    expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
    for (const stored of result.game_records.values()) {
      expect(stored.data_class).toBe("synthetic");
      expect(JSON.parse(jcs(readProgressGameRecord(stored) as unknown as Json))).toEqual(stored);
    }
  }, 120_000);

  it.each(["actor-rule-argmax", "random-legal-sample"])("plays %s alone, with the games the whole evaluation plays in it", async (only_match) => {
    const whole = await playProgress(options({ client: actorClient() }));
    const client = actorClient();
    const { record, game_records } = await playProgress(options({ client, only_match }));
    expect(record.matches).toEqual(whole.record.matches.filter((m) => m.match_id === only_match));
    expect(record.games).toEqual(whole.record.games.filter((row) => row.match_id === only_match));
    expect(record.plan).toEqual(whole.record.plan);
    expect([...game_records.keys()]).toEqual([`${only_match}-0.json`]);
    expect(client.modes).toEqual(new Set([only_match.split("-").at(-1)]));
    expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
  }, 120_000);

  it("refuses an unknown match, and one match beside an option that adds others", async () => {
    await expect(playProgress(options({ only_match: "previous-argmax" }))).rejects.toThrow(/--only-match must be one of actor-rule-argmax, actor-rule-sample, random-legal-argmax, random-legal-sample/);
    await expect(playProgress(options({ only_match: "actor-rule-argmax", damage_aware: { setup: damageAwareSetup(engine, FORMAT), match_budget_ms: 1 } }))).rejects.toThrow(/plays that match alone/);
  });

  describe("against the damage-aware baseline (ADR-018 slice 4)", () => {
    const setup = damageAwareSetup(engine, FORMAT);
    const damage = (change: Partial<NonNullable<ProgressOptions["damage_aware"]>> = {}): NonNullable<ProgressOptions["damage_aware"]> => ({ setup, match_budget_ms: 600_000, ...change });

    it("adds damage-aware-argmax and damage-aware-sample on the baselines' plan, with identity, counts and times", async () => {
      const client = actorClient();
      const result = await playProgress(options({ client, record_games: 2, damage_aware: damage() }));
      const { record } = result;
      expect(record.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "damage-aware-argmax", "damage-aware-sample", "random-legal-argmax", "random-legal-sample"]);
      const asked = client.asked;
      for (const mode of PROGRESS_MODES) {
        const match = record.matches.find((m) => m.match_id === `damage-aware-${mode}`) as (typeof record.matches)[number];
        expect(match.opponent).toEqual({ kind: "baseline", policy_id: DAMAGE_AWARE_POLICY_ID });
        expect(match.baseline?.identity_hash).toMatch(/^[0-9a-f]{64}$/);
        const rows = record.games.filter((row) => row.match_id === match.match_id);
        expect(rows.map((row) => [row.pair, row.candidate_seat])).toEqual([[0, "p1"], [0, "p2"]]);
        expect(rows.every((row) => row.baseline_counts !== undefined)).toBe(true);
        const decisions = rows.reduce((sum, row) => sum + (row.baseline_counts?.decisions ?? 0), 0);
        expect(match.baseline?.counts.decisions).toBe(decisions);
        expect(decisions).toBeGreaterThan(0);
        // The stored games of the match hold the seat that played the baseline and its counts, equal to the row's.
        for (const [index, row] of rows.entries()) {
          const stored = result.game_records.get(`${match.match_id}-${index}.json`) as ProgressGameRecord;
          const seat = row.candidate_seat === "p1" ? "p2" : "p1";
          expect(stored.baseline).toEqual({ seat, identity_hash: match.baseline?.identity_hash, counts: row.baseline_counts });
          expect(stored.policies[seat]).toBe(DAMAGE_AWARE_POLICY_ID);
        }
        expect(result.game_ms[match.match_id]?.max).toBeGreaterThanOrEqual(result.game_ms[match.match_id]?.mean ?? Infinity);
      }
      expect(record.matches.filter((m) => m.baseline !== undefined)).toHaveLength(2);
      expect(new Set(record.matches.flatMap((m) => (m.baseline === undefined ? [] : [m.baseline.identity_hash]))).size).toBe(1);
      // The baseline is scripted: the worker was asked only for the candidate's seats (the other four matches' too).
      const without = actorClient();
      await playProgress(options({ client: without, record_games: 2 }));
      expect(asked).toBeGreaterThan(without.asked);
      expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
      // The same plan, seeds and teams as the other baselines' games of the pair.
      const baseline = result.game_records.get("actor-rule-sample-1.json") as ProgressGameRecord;
      const versus = result.game_records.get("damage-aware-sample-1.json") as ProgressGameRecord;
      expect(versus.seed).toBe(baseline.seed);
      expect(versus.teams).toEqual(baseline.teams);
      expect(versus.pair).toBe(0);
    }, 300_000);

    it("carries a probe refusal of the baseline into the row, the match and the stored game, and omits the key at zero", async () => {
      let asked = 0;
      // The very first query of the run is refused by the probe; the actor answers that request with the actor-rule candidate.
      const probe: NonNullable<typeof setup.probe> = (context, query) => {
        asked += 1;
        if (asked === 1) throw new MechanicsProbeError("a refused declared state");
        return probeMechanics(context, query);
      };
      const result = await playProgress(options({ record_games: 2, damage_aware: damage({ setup: { ...setup, probe } }) }));
      const match = result.record.matches.find((m) => m.match_id === "damage-aware-argmax") as (typeof result.record.matches)[number];
      const rows = result.record.games.filter((row) => row.match_id === match.match_id);
      const refused = rows.reduce((sum, row) => sum + (row.baseline_counts?.probe_refusals ?? 0), 0);
      expect(refused).toBeGreaterThan(0);
      expect(match.baseline?.counts.probe_refusals).toBe(refused);
      const withKey = rows.findIndex((row) => row.baseline_counts?.probe_refusals !== undefined);
      expect(rows.some((row) => row.baseline_counts !== undefined && row.baseline_counts.probe_refusals === undefined)).toBe(true);
      if (withKey < 2) expect(result.game_records.get(`damage-aware-argmax-${withKey}.json`)?.baseline?.counts.probe_refusals).toBe(rows[withKey]?.baseline_counts?.probe_refusals);
      expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(result.record as unknown as Json)))).not.toThrow();
    }, 300_000);

    it("replays to the same bytes, and the other matches are those of a run without the baseline", async () => {
      const [a, b, plain] = [await playProgress(options({ damage_aware: damage() })), await playProgress(options({ damage_aware: damage() })), await playProgress(options())];
      expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
      expect([...a.game_records].map(([k, v]) => [k, jcs(v as unknown as Json)])).toEqual([...b.game_records].map(([k, v]) => [k, jcs(v as unknown as Json)]));
      const rest = (r: typeof a) => jcs(r.record.matches.filter((m) => m.baseline === undefined) as unknown as Json);
      expect(rest(a)).toBe(rest(plain));
    }, 300_000);

    it("plays damage-aware@v3 under match ids that cannot collide with v1's, with its own identity hash (#1183)", async () => {
      const v3 = damageAwareSetup(engine, FORMAT, "v3");
      const client = actorClient();
      const result = await playProgress(options({ client, record_games: 2, damage_aware: damage({ setup: v3, version: "v3" }) }));
      const { record } = result;
      expect(record.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "damage-aware-v3-argmax", "damage-aware-v3-sample", "random-legal-argmax", "random-legal-sample"]);
      for (const mode of PROGRESS_MODES) {
        const match = record.matches.find((m) => m.match_id === `damage-aware-v3-${mode}`) as (typeof record.matches)[number];
        expect(match.opponent).toEqual({ kind: "baseline", policy_id: "damage-aware@v3" });
        const rows = record.games.filter((row) => row.match_id === match.match_id);
        expect(rows.every((row) => row.baseline_counts !== undefined)).toBe(true);
        expect(match.baseline?.counts.decisions).toBe(rows.reduce((sum, row) => sum + (row.baseline_counts?.decisions ?? 0), 0));
        for (const [index, row] of rows.entries()) {
          const stored = result.game_records.get(`${match.match_id}-${index}.json`) as ProgressGameRecord;
          const seat = row.candidate_seat === "p1" ? "p2" : "p1";
          expect(stored.policies[seat]).toBe("damage-aware@v3");
          expect(stored.baseline?.seat).toBe(seat);
        }
      }
      const v1 = await playProgress(options({ record_games: 2, damage_aware: damage() }));
      const identity = (r: typeof result) => r.record.matches.find((m) => m.baseline !== undefined)?.baseline?.identity_hash;
      expect(identity(result)).toMatch(/^[0-9a-f]{64}$/);
      expect(identity(result)).not.toBe(identity(v1));
      // Same pairs, seeds and seats as v1: the other matches are identical, and a rerun is byte-identical.
      const rest = (r: typeof result) => jcs(r.record.matches.filter((m) => m.baseline === undefined) as unknown as Json);
      expect(rest(result)).toBe(rest(v1));
      const again = await playProgress(options({ record_games: 2, damage_aware: damage({ setup: v3, version: "v3" }) }));
      expect(jcs(again.record as unknown as Json)).toBe(jcs(result.record as unknown as Json));
      // A record that is not v3's cannot play as v3 (the actor refuses the policy id).
      await expect(playProgress(options({ damage_aware: damage({ version: "v3" }) }))).rejects.toThrow(/names another record version/);
    }, 600_000);

    it("fails the evaluation closed when a match passes its wall-clock budget", async () => {
      let now = 0;
      // Each reading of the clock moves a minute on: the first game of the first damage-aware match is already past a 90 s budget.
      const clock = () => (now += 60_000);
      await expect(playProgress(options({ damage_aware: damage({ match_budget_ms: 90_000, clock }) }))).rejects.toThrow(/damage-aware-argmax passed its wall-clock budget of 90000 ms/);
    }, 120_000);

    it("refuses what it cannot evaluate: no budget, epsilon above 0, another format, the Preview ablation", async () => {
      await expect(playProgress(options({ damage_aware: damage({ match_budget_ms: 0 }) }))).rejects.toThrow(/positive whole number/);
      const noisy = { ...setup, config: { ...setup.config, epsilon_ppm: 1 } };
      await expect(playProgress(options({ damage_aware: damage({ setup: noisy }) }))).rejects.toThrow(/epsilon_ppm 0/);
      const other = { ...setup, config: { ...setup.config, format_id: "gen9other" } };
      await expect(playProgress(options({ damage_aware: damage({ setup: other }) }))).rejects.toThrow(/another format/);
      const ablation = { generation: { generation: 0, checkpoint: "5".repeat(64), policy_id: `policy:${"6".repeat(64)}`, client: actorClient() }, random_policy_id: `policy:${"7".repeat(64)}` };
      await expect(playProgress(options({ ablation, damage_aware: damage() }))).rejects.toThrow(/ablation plays random-legal and actor-rule only/);
    });
  });

  describe("against the previous generation's frozen pair", () => {
    const previous = (client = actorClient()): NonNullable<ProgressOptions["previous"]> => ({
      checkpoints: { preview: "3".repeat(64), battle: "4".repeat(64) },
      policy_ids: { sample: `policy:${"e".repeat(64)}`, argmax: `policy:${"f".repeat(64)}` },
      client,
    });

    it("adds previous-sample and previous-argmax, each pair in its own mode, on the same plan and seeds", async () => {
      const client = actorClient();
      const other = actorClient();
      const result = await playProgress(options({ client, previous: previous(other), record_games: 2 }));
      const { record } = result;
      expect(record.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "previous-argmax", "previous-sample", "random-legal-argmax", "random-legal-sample"]);
      expect(record.games).toHaveLength(12);
      for (const mode of PROGRESS_MODES) {
        const match = record.matches.find((m) => m.match_id === `previous-${mode}`) as (typeof record.matches)[number];
        expect(match.mode).toBe(mode);
        expect(match.policy_id).toBe(options().policy_ids[mode]);
        expect(match.opponent).toEqual({ kind: "previous", policy_id: previous().policy_ids[mode], checkpoints: previous().checkpoints });
      }
      // Both pairs were queried, each in the mode of its match; the candidate's worker also served the baselines.
      expect(other.asked).toBeGreaterThan(0);
      expect(other.modes).toEqual(new Set(["sample", "argmax"]));
      expect(client.asked).toBeGreaterThan(other.asked);
      // Same plan: the previous games use the seeds and pairs of the baseline games, and name both policy ids.
      // Both games of a pair share the pair's battle seed and teams; the policies swap seats.
      const baseline = result.game_records.get("actor-rule-sample-1.json") as ProgressGameRecord;
      const versus = result.game_records.get("previous-sample-1.json") as ProgressGameRecord;
      expect(versus.seed).toBe(baseline.seed);
      expect(versus.teams).toEqual(baseline.teams);
      expect(versus.seed).toBe(progressGameStreams(config.seeds.run_key, 0).seed);
      expect(versus.pair).toBe(0);
      const seats = (g: ProgressGameRecord): string[] => [g.policies.p1, g.policies.p2];
      expect(seats(versus).sort()).toEqual([options().policy_ids.sample, previous().policy_ids.sample].sort());
      // The candidate sits on p2 in an odd game.
      expect(versus.policies.p2).toBe(options().policy_ids.sample);
      expect(Object.keys(result.wall_ms)).toHaveLength(6);
    }, 240_000);

    it("is byte-identical when run twice", async () => {
      const run = () => playProgress(options({ previous: previous() }));
      const [a, b] = [await run(), await run()];
      expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
      for (const [name, stored] of a.game_records) expect(jcs(stored as unknown as Json)).toBe(jcs(b.game_records.get(name) as unknown as Json));
    }, 240_000);

    it("still refuses a progress seed equal to a committed plan's before any game is played", async () => {
      const seed = progressGameStreams(config.seeds.run_key, 0).seed;
      const other = actorClient();
      await expect(playProgress(options({ previous: previous(other), league_seeds: new Set([seed]) }))).rejects.toThrow(/equals a seed of a committed plan/);
      expect(other.asked).toBe(0);
    });
  });

  describe("against fixed earlier generations (anchors)", () => {
    const anchor = (generation: number, client = actorClient()): NonNullable<ProgressOptions["anchors"]>[number] => ({
      generation,
      checkpoints: { preview: String(generation + 5).repeat(64), battle: String(generation + 6).repeat(64) },
      policy_ids: { sample: `policy:${String(generation + 1).repeat(64)}`, argmax: `policy:${String(generation + 2).repeat(64)}` },
      client,
    });

    it("plays each pair from both seats, the teams on their seats, on the baselines' pairs and one seed per pair", async () => {
      const client = actorClient();
      const other = actorClient();
      const result = await playProgress(options({ generation: 3, client, anchors: [anchor(0, other), anchor(2)], anchor_games: 4, games: 2, record_games: 2 }));
      const { record } = result;
      expect(record.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "anchor-g0-argmax", "anchor-g0-sample", "anchor-g2-argmax", "anchor-g2-sample", "random-legal-argmax", "random-legal-sample"].sort());
      expect(record.plan).toMatchObject({ games_per_match: 2, anchor_games_per_match: 4, recorded_games_per_match: 2 });
      expect(record.teams.pairs_used).toBe(2); // the anchors' two pairs
      const match = record.matches.find((m) => m.match_id === "anchor-g0-sample") as (typeof record.matches)[number];
      expect(match).toMatchObject({ games: 4, mode: "sample", opponent: { kind: "anchor", generation: 0, policy_id: anchor(0).policy_ids.sample, checkpoints: anchor(0).checkpoints } });
      expect(match.game_record_hashes).toHaveLength(2);
      const rows = record.games.filter((r) => r.match_id === "anchor-g0-sample");
      expect(rows.map((r) => [r.game, r.pair, r.candidate_seat])).toEqual([[0, 0, "p1"], [1, 0, "p2"], [2, 1, "p1"], [3, 1, "p2"]]);
      // Both games of pair 0 share progress-seed/1's seed for the pair, and the teams stay on their seats.
      const [a, b] = [0, 1].map((k) => result.game_records.get(`anchor-g0-sample-${k}.json`) as ProgressGameRecord);
      expect([a?.seed, b?.seed]).toEqual([progressGameStreams(config.seeds.run_key, 0).seed, progressGameStreams(config.seeds.run_key, 0).seed]);
      expect([a?.game, a?.pair, b?.game, b?.pair]).toEqual([0, 0, 1, 0]);
      expect(a?.teams).toEqual(b?.teams);
      expect(a?.policies).toEqual({ p1: options().policy_ids.sample, p2: anchor(0).policy_ids.sample });
      expect(b?.policies).toEqual({ p1: anchor(0).policy_ids.sample, p2: options().policy_ids.sample });
      // Every anchor's worker was queried, in the mode of its match.
      expect(other.asked).toBeGreaterThan(0);
      expect(other.modes).toEqual(new Set(["sample", "argmax"]));
      expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
      expect(Object.keys(result.wall_ms)).toHaveLength(8);
    }, 300_000);

    it("is byte-identical when run twice", async () => {
      const run = () => playProgress(options({ generation: 2, anchors: [anchor(0)], anchor_games: 2 }));
      const [a, b] = [await run(), await run()];
      expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
      for (const [name, stored] of a.game_records) expect(jcs(stored as unknown as Json)).toBe(jcs(b.game_records.get(name) as unknown as Json));
    }, 240_000);

    it("stores no more anchor games than the anchor match has", async () => {
      const result = await playProgress(options({ generation: 2, anchors: [anchor(0)], anchor_games: 2, games: 4, record_games: 4 }));
      const match = result.record.matches.find((m) => m.match_id === "anchor-g0-sample") as (typeof result.record.matches)[number];
      expect(match.game_record_hashes).toHaveLength(2);
      expect(result.record.teams.pairs_used).toBe(2);
    }, 300_000);

    it("refuses wrong anchor arguments before any game", async () => {
      const worker = actorClient();
      const plain = (change: Partial<ProgressOptions>) => playProgress(options({ generation: 2, ...change }));
      await expect(plain({ anchors: [anchor(0, worker)] })).rejects.toThrow(/at least 2/);
      await expect(plain({ anchor_games: 2 })).rejects.toThrow(/needs at least one anchor/);
      await expect(plain({ anchors: [anchor(0, worker)], anchor_games: 3 })).rejects.toThrow(/even integer/);
      await expect(plain({ anchors: [anchor(0, worker), anchor(0)], anchor_games: 2 })).rejects.toThrow(/may be given once/);
      await expect(plain({ anchors: [anchor(2, worker)], anchor_games: 2 })).rejects.toThrow(/earlier generation/);
      await expect(plain({ anchors: [anchor(0, worker)], anchor_games: 2 * pool.teams.length })).rejects.toThrow(/disjoint team pairs/);
      expect(worker.asked).toBe(0);
    });

    it("checks the anchor seeds against the committed plans too", async () => {
      const seed = progressGameStreams(config.seeds.run_key, 1).seed; // the anchors' second pair
      await expect(playProgress(options({ generation: 2, anchors: [anchor(0)], anchor_games: 4, games: 2, league_seeds: new Set([seed]) }))).rejects.toThrow(/equals a seed of a committed plan/);
    });
  });

  describe("against another run's frozen pair (cross-run)", () => {
    const versus = (client = actorClient(), run_id = "other-run"): NonNullable<ProgressOptions["versus"]> => ({
      run_id,
      run_config_hash: "e".repeat(64),
      generation: 3,
      checkpoints: { preview: "5".repeat(64), battle: "6".repeat(64) },
      policy_ids: { sample: `policy:${"3".repeat(64)}`, argmax: `policy:${"4".repeat(64)}` },
      client,
    });

    it("plays each pair from both seats against the other run's worker, on the baselines' pairs and seeds", async () => {
      const other = actorClient();
      const result = await playProgress(options({ versus: versus(other), run_games: 4, games: 2, record_games: 2 }));
      const { record } = result;
      expect(record.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "random-legal-argmax", "random-legal-sample", "run-argmax", "run-sample"]);
      expect(record.plan).toMatchObject({ games_per_match: 2, run_games_per_match: 4 });
      expect(record.teams.pairs_used).toBe(2);
      const match = record.matches.find((m) => m.match_id === "run-sample") as (typeof record.matches)[number];
      expect(match).toMatchObject({ games: 4, mode: "sample", opponent: { kind: "run", run_id: "other-run", run_config_hash: "e".repeat(64), generation: 3, policy_id: versus().policy_ids.sample, checkpoints: versus().checkpoints } });
      const rows = record.games.filter((r) => r.match_id === "run-sample");
      expect(rows.map((r) => [r.game, r.pair, r.candidate_seat])).toEqual([[0, 0, "p1"], [1, 0, "p2"], [2, 1, "p1"], [3, 1, "p2"]]);
      const [a, b] = [0, 1].map((k) => result.game_records.get(`run-sample-${k}.json`) as ProgressGameRecord) as [ProgressGameRecord, ProgressGameRecord];
      expect(a.seed).toBe(progressGameStreams(config.seeds.run_key, 0).seed);
      expect(b.seed).toBe(a.seed);
      expect(a.policies).toEqual({ p1: options().policy_ids.sample, p2: versus().policy_ids.sample });
      expect(b.policies).toEqual({ p1: versus().policy_ids.sample, p2: options().policy_ids.sample });
      expect(other.asked).toBeGreaterThan(0);
      expect(other.modes).toEqual(new Set(["sample", "argmax"]));
      expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
    }, 300_000);

    it("is byte-identical when run twice", async () => {
      const run = () => playProgress(options({ versus: versus(), run_games: 2 }));
      const [a, b] = [await run(), await run()];
      expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
    }, 240_000);

    it("refuses wrong arguments before any game", async () => {
      const worker = actorClient();
      const plain = (change: Partial<ProgressOptions>) => playProgress(options(change));
      await expect(plain({ versus: versus(worker) })).rejects.toThrow(/at least 2 when another run/);
      await expect(plain({ run_games: 2 })).rejects.toThrow(/needs another run/);
      await expect(plain({ versus: versus(worker), run_games: 3 })).rejects.toThrow(/even integer/);
      await expect(plain({ versus: versus(worker, config.seeds.run_key), run_games: 2 })).rejects.toThrow(/same run key/);
      await expect(plain({ versus: versus(worker), run_games: 2 * pool.teams.length })).rejects.toThrow(/disjoint team pairs/);
      expect(worker.asked).toBe(0);
    });

    it("is not played with the ablation", async () => {
      const other = actorClient();
      const ablation = { generation: { generation: 0, checkpoint: "7".repeat(64), policy_id: `policy:${"8".repeat(64)}`, client: other }, random_policy_id: `policy:${"9".repeat(64)}` };
      await expect(playProgress(options({ generation: 2, ablation, versus: versus(other), run_games: 2 }))).rejects.toThrow(/played alone/);
    });

    it("checks the seeds against the plans it is given", async () => {
      const seed = progressGameStreams(config.seeds.run_key, 1).seed;
      await expect(playProgress(options({ versus: versus(), run_games: 4, league_seeds: new Set([seed]) }))).rejects.toThrow(/equals a seed of a committed plan/);
    });
  });

  describe("the Team Preview ablation", () => {
    const ablation = (generationClient = actorClient()): NonNullable<ProgressOptions["ablation"]> => ({
      generation: { generation: 0, checkpoint: "7".repeat(64), policy_id: `policy:${"8".repeat(64)}`, client: generationClient },
      random_policy_id: `policy:${"9".repeat(64)}`,
    });

    it("plays three Previews against both baselines, argmax, on the same pairs and seeds, and asks the worker for no random Preview", async () => {
      const client = actorClient();
      const earlier = actorClient();
      const result = await playProgress(options({ generation: 1, client, ablation: ablation(earlier), games: 2, record_games: 2 }));
      const { record } = result;
      expect(record.matches.map((m) => m.match_id)).toEqual(["preview-g0-actor-rule-argmax", "preview-g0-random-legal-argmax", "preview-learned-actor-rule-argmax", "preview-learned-random-legal-argmax", "preview-random-actor-rule-argmax", "preview-random-random-legal-argmax"]);
      expect(new Set(record.matches.map((m) => m.mode))).toEqual(new Set(["argmax"]));
      const byId = new Map(record.matches.map((m) => [m.match_id, m]));
      expect(byId.get("preview-learned-actor-rule-argmax")).toMatchObject({ candidate_preview: { kind: "learned" }, policy_id: options().policy_ids.argmax });
      expect(byId.get("preview-random-actor-rule-argmax")).toMatchObject({ candidate_preview: { kind: "random" }, policy_id: ablation().random_policy_id });
      expect(byId.get("preview-g0-actor-rule-argmax")).toMatchObject({ candidate_preview: { kind: "generation", generation: 0, checkpoint: "7".repeat(64) }, policy_id: ablation().generation.policy_id });
      // The same pair, seed and both seats in every match; teams stay on their seats.
      const games = [...result.game_records.values()];
      expect(new Set(games.map((g) => g.seed))).toEqual(new Set([progressGameStreams(config.seeds.run_key, 0).seed]));
      for (const g of games) expect(g.teams).toEqual(games[0]?.teams);
      const learned = result.game_records.get("preview-learned-actor-rule-argmax-1.json") as ProgressGameRecord;
      const random = result.game_records.get("preview-random-actor-rule-argmax-1.json") as ProgressGameRecord;
      expect([learned.policies.p2, random.policies.p2]).toEqual([options().policy_ids.argmax, ablation().random_policy_id]);
      // The worker is asked for the Preview in the learned and the earlier-generation matches only: 2 baselines x 2 games each.
      expect(client.previews).toBe(4 + 0);
      expect(earlier.previews).toBe(4);
      expect(client.asked).toBeGreaterThan(client.previews);
      expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
    }, 300_000);

    it("plays a random Preview among the legal Preview choices, different for the two seats and reproducible", async () => {
      const run = () => playProgress(options({ generation: 1, ablation: ablation(), games: 4, record_games: 4 }));
      const [a, b] = [await run(), await run()];
      expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
      for (const [name, stored] of a.game_records) expect(jcs(stored as unknown as Json)).toBe(jcs(b.game_records.get(name) as unknown as Json));
      // Every random Preview choice is one the engine's request listed (the game record keeps each decision's candidates).
      const previews = [...a.game_records.entries()].filter(([name]) => name.startsWith("preview-random-")).flatMap(([, g]) => g.decisions.filter((d) => d.request_seq === 1));
      expect(previews.length).toBeGreaterThan(0);
      for (const d of previews) expect(d.candidates.map((c) => c.choice)).toContain(d.chosen);
      // The seed is per seat and game: the labels differ, so the streams do.
      expect(randomPreviewSeed("sodium,a", 0, "p1")).not.toBe(randomPreviewSeed("sodium,a", 0, "p2"));
      expect(randomPreviewSeed("sodium,a", 0, "p1")).not.toBe(randomPreviewSeed("sodium,a", 1, "p1"));
      expect(randomPreviewSeed("sodium,a", 0, "p1")).toBe(randomPreviewSeed("sodium,a", 0, "p1"));
      // Known answers, computed outside the TS code with Python's hashlib over the JCS of the policy stream label.
      expect(randomPreviewSeed("sodium,0123456789abcdef0123456789abcdef", 0, "p1")).toBe(5868395);
      expect(randomPreviewSeed("sodium,0123456789abcdef0123456789abcdef", 3, "p2")).toBe(221793958);
    }, 300_000);

    it("is played alone and from an earlier generation", async () => {
      const other = actorClient();
      const anchor = { generation: 0, checkpoints: { preview: "3".repeat(64), battle: "4".repeat(64) }, policy_ids: { sample: `policy:${"e".repeat(64)}`, argmax: `policy:${"f".repeat(64)}` }, client: other };
      await expect(playProgress(options({ generation: 2, ablation: ablation(), anchors: [anchor], anchor_games: 2 }))).rejects.toThrow(/played alone/);
      await expect(playProgress(options({ generation: 1, ablation: { ...ablation(), generation: { ...ablation().generation, generation: 1 } } }))).rejects.toThrow(/earlier generation/);
      expect(other.asked).toBe(0);
    });
  });

  it("is byte-identical when run twice", async () => {
    const a = await playProgress(options());
    const b = await playProgress(options());
    expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
    expect(progressRecordHash(a.record)).toBe(progressRecordHash(b.record));
    for (const [name, stored] of a.game_records) expect(jcs(stored as unknown as Json)).toBe(jcs(b.game_records.get(name) as unknown as Json));
  }, 120_000);

  it("never plays a team of the pairing twice within a match", async () => {
    const result = await playProgress(options({ games: 6, record_games: 6 }));
    for (const match of result.record.matches) {
      const stored = [...result.game_records.entries()].filter(([name]) => name.startsWith(`${match.match_id}-`)).map(([, g]) => g);
      // Three pairs, each played twice with the same two teams on the same seats.
      expect(new Set(stored.flatMap((g) => [g.teams.p1.team_hash, g.teams.p2.team_hash])).size).toBe(6);
      for (const g of stored) expect(g.teams).toEqual(stored[g.game & ~1]?.teams);
    }
    const trained = new Set(pool.teams.map((t) => teamHash(t.sets)));
    for (const g of result.game_records.values()) for (const seat of ["p1", "p2"] as const) expect(trained.has(g.teams[seat].team_hash)).toBe(true);
  }, 120_000);

  it("replays a stored game on the engine to its omniscient_log_sha256", async () => {
    const { game_records } = await playProgress(options({ games: 2, record_games: 2 }));
    expect(game_records.size).toBe(8);
    for (const stored of game_records.values()) {
      const choices = stored.decisions.map((d) => ({ player: d.player, request_seq: d.request_seq, choice: d.chosen }));
      const replay = await runBattle({
        engine,
        formatId: config.format_id,
        seed: stored.seed,
        teams: { p1: stored.teams.p1.team as never, p2: stored.teams.p2.team as never },
        actors: { p1: replayActor(choices, "p1"), p2: replayActor(choices, "p2") },
        maxTurns: config.generation.max_turns,
      });
      if (stored.outcome.kind === "played") {
        expect(omniscientLogHash(replay.omniscient_log)).toBe(stored.omniscient_log_sha256);
        expect(replay.turns).toBe(stored.outcome.turns);
      }
    }
  }, 120_000);

  it("scores a policy forfeit as a loss for the failing side and keeps its cause", async () => {
    // The stand-in worker crashes on its third query of the evaluation: a candidate forfeit.
    const client = actorClient((n) => (n === 3 ? new Error("worker died") : undefined));
    const { record } = await playProgress(options({ client, games: 2, record_games: 1 }));
    const first = record.matches[0] as (typeof record.matches)[number];
    expect(first.forfeits).toEqual([{ side: "candidate", cause: "crash", count: 1 }]);
    expect(first.losses).toBe(1);
    expect(record.games[0]?.outcome).toMatchObject({ kind: "forfeit", loser: "candidate", cause: "crash" });
  }, 120_000);

  it("fails the whole evaluation on a harness incident and returns nothing", async () => {
    const client = actorClient((n) => (n === 2 ? new PolicyProtocolError("bad query") : undefined));
    await expect(playProgress(options({ client }))).rejects.toThrow(/policy_protocol/);
  });

  it("refuses record_games above games", async () => {
    await expect(playProgress(options({ record_games: 3 }))).rejects.toThrow(ProgressError);
  });

  it("writes progress.json and the games, durable and canonical", async () => {
    const result = await playProgress(options());
    const dir = join(scratch, "out");
    writeProgress(dir, result);
    expect(readdirSync(dir).sort()).toEqual(["games", "progress.json"]);
    expect(readFileSync(join(dir, "progress.json"), "utf8")).toBe(`${jcs(result.record as unknown as Json)}\n`);
    expect(readdirSync(join(dir, "games"))).toHaveLength(4);
  }, 120_000);
});

describe("extra play modes (--modes, #1044)", () => {
  const T5: ExtraMode = { play: { temperature_ppm: 500_000 }, policy_id: `policy:${"7".repeat(64)}` };
  const BOTH: ExtraMode = { play: { temperature_ppm: 500_000, truncation: { kind: "threshold", min_ppm: 30_000 } }, policy_id: `policy:${"8".repeat(64)}` };
  const TH: ExtraMode = { play: { truncation: { kind: "threshold", min_ppm: 30_000 } }, policy_id: `policy:${"9".repeat(64)}` };

  it("plays each extra mode against both baselines on the same pairs and seeds, with the settings in every query", async () => {
    const client = actorClient();
    const result = await playProgress(options({ client, extra_modes: [T5, BOTH], games: 2, record_games: 2 }));
    const { record } = result;
    expect(record.matches.map((m) => m.match_id)).toEqual(
      ["actor-rule", "random-legal"].flatMap((opponent) => ["argmax", "sample", "sample-t500000", "sample-t500000-th30000"].map((mode) => `${opponent}-${mode}`)),
    );
    const match = record.matches.find((m) => m.match_id === "actor-rule-sample-t500000-th30000") as (typeof record.matches)[number];
    expect(match).toMatchObject({ mode: "sample", policy_id: BOTH.policy_id, temperature_ppm: 500_000, truncation: { kind: "threshold", min_ppm: 30_000 }, opponent: { kind: "baseline", policy_id: "actor-rule@v1" } });
    const temperatureOnly = record.matches.find((m) => m.match_id === "actor-rule-sample-t500000") as (typeof record.matches)[number];
    expect(temperatureOnly.temperature_ppm).toBe(500_000);
    expect(temperatureOnly.truncation).toBeUndefined();
    const plain = record.matches.find((m) => m.match_id === "actor-rule-sample") as (typeof record.matches)[number];
    expect(plain.temperature_ppm).toBeUndefined();
    // the queries carry the settings (and the plain modes' queries do not)
    expect(client.plays.has('{"kind":"argmax"}')).toBe(true);
    const sampled = [...client.plays].filter((p) => p.includes("sample"));
    expect(sampled.some((p) => p.includes('"temperature_ppm":500000') && p.includes('"truncation":{"kind":"threshold","min_ppm":30000}'))).toBe(true);
    expect(sampled.some((p) => p.includes('"temperature_ppm":500000') && !p.includes("truncation"))).toBe(true);
    expect(sampled.some((p) => !p.includes("temperature_ppm") && !p.includes("truncation"))).toBe(true);
    // same pairs, seats and seeds as the plain modes: the games share the pair's seed and teams
    const [plainGame, extraGame] = ["actor-rule-sample-0.json", "actor-rule-sample-t500000-0.json"].map((name) => result.game_records.get(name) as ProgressGameRecord);
    expect(extraGame?.seed).toBe(plainGame?.seed);
    expect(extraGame?.teams).toEqual(plainGame?.teams);
    expect(extraGame?.policies).toEqual({ p1: T5.policy_id, p2: "actor-rule@v1" });
    expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
    expect(matchSuffix(BOTH.play)).toBe("-t500000-th30000");
  }, 300_000);

  it("is byte-identical when run twice, and without extra modes the record is today's", async () => {
    const run = (extra: readonly ExtraMode[] | undefined) => playProgress(options({ ...(extra === undefined ? {} : { extra_modes: extra }) }));
    const [a, b] = [await run([TH]), await run([TH])];
    expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
    const plain = await run(undefined);
    const empty = await run([]);
    expect(jcs(plain.record as unknown as Json)).toBe(jcs(empty.record as unknown as Json));
    expect(plain.record.matches.every((m) => m.temperature_ppm === undefined && m.truncation === undefined)).toBe(true);
    // the plain matches of an evaluation with an extra mode equal the plain evaluation's
    const kept = a.record.matches.filter((m) => !m.match_id.includes("-th30000"));
    expect(jcs(kept as unknown as Json)).toBe(jcs(plain.record.matches as unknown as Json));
  }, 300_000);

  describe("head to head", () => {
    const other = (client = actorClient()): NonNullable<ProgressOptions["versus"]> => ({
      run_id: "other-run",
      run_config_hash: "e".repeat(64),
      generation: 3,
      checkpoints: { preview: "5".repeat(64), battle: "6".repeat(64) },
      policy_ids: { sample: `policy:${"3".repeat(64)}`, argmax: `policy:${"4".repeat(64)}` },
      client,
    });
    const theirs = `policy:${"5".repeat(64)}`;

    it("plays both sides in the mode", async () => {
      const mine = actorClient();
      const worker = actorClient();
      const result = await playProgress(options({ client: mine, versus: other(worker), run_games: 2, games: 2, record_games: 2, extra_modes: [{ ...T5, versus_policy_id: theirs }] }));
      const match = result.record.matches.find((m) => m.match_id === "run-sample-t500000") as (typeof result.record.matches)[number];
      expect(match).toMatchObject({ mode: "sample", temperature_ppm: 500_000, policy_id: T5.policy_id, opponent: { kind: "run", policy_id: theirs } });
      // a test reads the queries: the other run's worker was asked at the same temperature, and so was this run's
      expect([...worker.plays].filter((p) => p.includes("sample"))).toEqual(['{"kind":"sample"}', '{"kind":"sample","temperature_ppm":500000}']); // the plain run-sample match, then the extra mode
      expect([...mine.plays].some((p) => p.includes('"temperature_ppm":500000'))).toBe(true);
      const game = result.game_records.get("run-sample-t500000-0.json") as ProgressGameRecord;
      expect(game.policies).toEqual({ p1: T5.policy_id, p2: theirs });
      expect(result.game_records.get("run-sample-t500000-1.json")?.policies).toEqual({ p1: theirs, p2: T5.policy_id });
      expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(result.record as unknown as Json)))).not.toThrow();
    }, 300_000);

    it("needs the other run's policy id exactly when another run is played", async () => {
      await expect(playProgress(options({ versus: other(), run_games: 2, extra_modes: [T5] }))).rejects.toThrow(/other run's policy id/);
      await expect(playProgress(options({ extra_modes: [{ ...T5, versus_policy_id: theirs }] }))).rejects.toThrow(/other run's policy id/);
    });
  });

  it("refuses a mode with no settings, a mode twice and a mode beside the search", async () => {
    await expect(playProgress(options({ extra_modes: [{ play: {}, policy_id: T5.policy_id }] }))).rejects.toThrow(/sets a temperature or a threshold/);
    await expect(playProgress(options({ extra_modes: [T5, { ...T5, policy_id: BOTH.policy_id }] }))).rejects.toThrow(/given once/);
    await expect(playProgress(options({ extra_modes: [T5], ablation: { generation: { generation: 0, checkpoint: "9".repeat(64), policy_id: `policy:${"b".repeat(64)}`, client: actorClient() }, random_policy_id: `policy:${"a".repeat(64)}` } }))).rejects.toThrow(/not played with the Preview ablation/);
  });
});

describe("open-sheet matches (--team-sheets open, ADR-027 section 5a, ADR-017 erratum E4)", () => {
  const OPEN = ACTIVE_OPEN_FORMAT;

  it("plays an open twin of every baseline match on the same pairs, seeds and seats, under the open manifest, and keeps the closed matches' bytes", async () => {
    const closedOnly = await playProgress(options());
    const result = await playProgress(options({ open_format: OPEN }));
    const { record } = result;
    expect(record.matches.map((m) => m.match_id)).toEqual(["actor-rule-argmax", "actor-rule-sample", "open-actor-rule-argmax", "open-actor-rule-sample", "open-random-legal-argmax", "open-random-legal-sample", "random-legal-argmax", "random-legal-sample"]);
    expect(record.matches.filter((m) => m.team_sheets === "open").map((m) => m.match_id)).toEqual(record.matches.filter((m) => m.match_id.startsWith("open-")).map((m) => m.match_id));
    expect(record.game_manifests?.map((m) => m.format_id).sort()).toEqual([OPEN, record.version_manifest.format_id].sort());
    expect(record.version_manifest).toEqual(closedOnly.record.version_manifest);
    // the open twin plays the closed match's pairs, seats and seeds
    const closed = result.game_records.get("actor-rule-argmax-0.json") as ProgressGameRecord;
    const open = result.game_records.get("open-actor-rule-argmax-0.json") as ProgressGameRecord;
    expect(open.seed).toBe(closed.seed);
    expect(open.teams).toEqual(closed.teams);
    expect(closed.version_manifest.format_id).toBe(record.version_manifest.format_id);
    expect(open.version_manifest.format_id).toBe(OPEN);
    expect(open.version_manifest.showdown_commit).toBe(closed.version_manifest.showdown_commit);
    // the open games carry the engine's team sheets in the omniscient log
    expect(open.omniscient_log.some((line) => line.startsWith("|showteam|"))).toBe(true);
    expect(closed.omniscient_log.some((line) => line.startsWith("|showteam|"))).toBe(false);
    // the closed matches are exactly what an evaluation without the option records
    for (const match of closedOnly.record.matches) expect(record.matches.find((m) => m.match_id === match.match_id)).toEqual(match);
    expect(() => readProgressEvaluationRecordV2(JSON.parse(jcs(record as unknown as Json)))).not.toThrow();
  }, 600_000);

  it("is byte-identical when run twice", async () => {
    const [a, b] = [await playProgress(options({ open_format: OPEN })), await playProgress(options({ open_format: OPEN }))];
    expect(jcs(a.record as unknown as Json)).toBe(jcs(b.record as unknown as Json));
    for (const [name, stored] of a.game_records) expect(jcs(stored as unknown as Json)).toBe(jcs(b.game_records.get(name) as unknown as Json));
  }, 600_000);

  it("plays the damage-aware baseline in the open format too, under the one identity of its closed-format records", async () => {
    const setup = damageAwareSetup(engine, FORMAT);
    const result = await playProgress(options({ open_format: OPEN, damage_aware: { setup, match_budget_ms: 600_000 } }));
    const byId = new Map(result.record.matches.map((m) => [m.match_id, m]));
    const closed = byId.get("damage-aware-argmax");
    const open = byId.get("open-damage-aware-argmax");
    expect(open?.team_sheets).toBe("open");
    expect(open?.baseline?.identity_hash).toBe(closed?.baseline?.identity_hash);
    expect(open?.baseline?.counts.decisions).toBeGreaterThan(0);
  }, 600_000);

  it("refuses a format that is not the open-sheet variant of the run's, and the options it does not play with", async () => {
    await expect(playProgress(options({ open_format: FORMAT }))).rejects.toThrow(ProgressError);
    await expect(playProgress(options({ open_format: "gen9championsvgc2026regmcbo5" }))).rejects.toThrow(/open format is not/);
    const anchor = { generation: 0, checkpoints: { preview: "3".repeat(64), battle: "4".repeat(64) }, policy_ids: { sample: `policy:${"e".repeat(64)}`, argmax: `policy:${"f".repeat(64)}` }, client: actorClient() };
    await expect(playProgress(options({ open_format: OPEN, anchors: [anchor], anchor_games: 2 }))).rejects.toThrow(/no anchors and no previous-generation/);
    await expect(playProgress(options({ open_format: OPEN, ablation: { generation: { generation: 0, checkpoint: "5".repeat(64), policy_id: `policy:${"6".repeat(64)}`, client: actorClient() }, random_policy_id: `policy:${"7".repeat(64)}` } }))).rejects.toThrow(/not played with the Preview ablation/);
  }, 120_000);
});

describe("buildProgressGameRecord", () => {
  const played = async (): Promise<PlayedGame> => {
    const team = pool.teams[0]?.sets as never;
    return playGame({ engine, formatId: FORMAT, seed: progressGameStreams("r", 0).seed, teams: { p1: team, p2: team }, actors: { p1: firstLegal, p2: firstLegal }, maxTurns: 2 });
  };
  const facts = (game: PlayedGame) => ({ run_id: "r", generation: 1, match_id: "m", game: 0, teams: { p1: pool.teams[0]?.sets as never, p2: pool.teams[0]?.sets as never }, policies: { p1: "a@1", p2: "b@1" }, played: game });

  it("records a refused pending choice beside the chosen one", async () => {
    const game = await played();
    ((game.record as { choices: { refused?: string }[] }).choices[0] as { refused?: string }).refused = "[Unavailable choice] a hidden reason";
    const stored = buildProgressGameRecord(facts(game));
    expect(stored.decisions[0]?.refused).toBe("[Unavailable choice] a hidden reason");
    expect(stored.decisions[1]).not.toHaveProperty("refused");
  });

  it("stores decisions by request then seat, whichever seat's worker answered first", async () => {
    const game = await played();
    const expected = buildProgressGameRecord(facts(game));
    const choices = (game.record as { choices: unknown[] }).choices;
    choices.reverse();
    const reversed = buildProgressGameRecord(facts(game));
    expect(jcs(reversed as unknown as Json)).toBe(jcs(expected as unknown as Json));
    expect(expected.decisions.map((d) => [d.request_seq, d.player])).toEqual([...expected.decisions].map((d) => [d.request_seq, d.player]).sort((a, b) => (a[0] as number) - (b[0] as number) || String(a[1]).localeCompare(String(b[1]))));
  });

  it("records a forfeit by seat, with its cause and request", async () => {
    const team = pool.teams[0]?.sets as never;
    const dies = guardActor(() => Promise.reject(new Error("worker died")), { role: "policy", latency_budget: { preview_ms: 1000, battle_ms: 1000 } });
    const game = await playGame({ engine, formatId: FORMAT, seed: progressGameStreams("r", 0).seed, teams: { p1: team, p2: team }, actors: { p1: firstLegal, p2: dies }, maxTurns: 2 });
    const stored = buildProgressGameRecord(facts(game));
    expect(stored.outcome).toMatchObject({ kind: "forfeit", loser: "p2", cause: "crash", request_seq: 1 });
  });

  it("refuses a choice that names a request the record does not hold", async () => {
    const game = await played();
    (game.record as { requests: { p1: unknown[] } }).requests.p1 = [];
    expect(() => buildProgressGameRecord(facts(game))).toThrow(/names a request the record does not hold/);
  });

  it("refuses an incident game", () => {
    const played = { outcome: { kind: "incident" as const, incident: "unclassified" as const, message: "x" }, record: null };
    expect(() => buildProgressGameRecord({ run_id: "r", generation: 1, match_id: "m", game: 0, teams: { p1: [], p2: [] }, policies: { p1: "a@1", p2: "b@1" }, played })).toThrow(/incident/);
  });
});

describe("committedPlanSeeds", () => {
  it("collects the battle seeds of every committed generation's plan, skipping generation 0 and anything else", () => {
    const run = join(scratch, "seeds-run");
    mkdirSync(join(run, "generations", "g000000"), { recursive: true }); // plays nothing: no plan.json
    mkdirSync(join(run, "generations", "g000001"));
    mkdirSync(join(run, "generations", "g000002"));
    mkdirSync(join(run, "generations", ".g000003.partial"));
    writeFileSync(join(run, "generations", "g000001", "plan.json"), JSON.stringify([{ seed: "sodium,a" }, { seed: "sodium,b" }]));
    writeFileSync(join(run, "generations", "g000002", "plan.json"), JSON.stringify([{ seed: "sodium,c" }]));
    writeFileSync(join(run, "generations", ".g000003.partial", "plan.json"), JSON.stringify([{ seed: "sodium,partial" }]));
    expect([...committedPlanSeeds(run)].sort()).toEqual(["sodium,a", "sodium,b", "sodium,c"]);
  });

  it("does not hide a plan it cannot read", () => {
    const run = join(scratch, "seeds-broken");
    mkdirSync(join(run, "generations", "g000001", "plan.json"), { recursive: true }); // a directory where the file belongs
    expect(() => committedPlanSeeds(run)).toThrow(/EISDIR/);
  });
});
