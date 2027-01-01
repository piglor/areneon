// Writing a finished native game elsewhere (`native-record-task.ts`): a task that crossed as plain data gives the files, the result and the errors of the play process's own writer.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { ACTIVE_OPEN_FORMAT } from "../src/active-regulation.ts";
import { activeFormatSample } from "../src/active-sample.ts";
import { firstLegal } from "../src/golden.ts";
import { type AuditDigest, type Engine, isHeld, loadEngine, NativeAuditError, type NativeAttemptResult, type NativeGameRecord, NativeRecordError, type RecordTask, type RecordWriter, writeRecordTask } from "../src/index.ts";
import { type GamePlan, type GenerationOptions, type NativePlay, planGeneration, playGeneration, poolShape, trainingTeamPool, type TrainingPool } from "../src/league-generation.ts";
import { runBattle } from "../src/runner.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import { readTrainingRunConfig } from "../src/training-run-config.ts";

const engine: Engine = loadEngine();
const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8")) as Record<string, unknown>);
const config = readTrainingRunConfig(tiny);
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
let pool: TrainingPool;
let dir: string;
beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-record-task-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** What the audit recomputes here: the digest of the seat's own channel. */
const digest: AuditDigest = (observation) => Promise.resolve(createHash("sha256").update(JSON.stringify(observation.log)).digest("hex"));
const digestAt = (channel: readonly string[], request_seq: number): string => {
  let seen = 0;
  const end = channel.findIndex((line) => line.startsWith("|request|") && ++seen === request_seq);
  return createHash("sha256").update(JSON.stringify(channel.slice(0, end + 1))).digest("hex");
};

const backend = (change: (record: NativeGameRecord) => NativeGameRecord = (record) => record): NativePlay["play"] =>
  async function* (entries: readonly GamePlan[]) {
    for (const entry of entries) {
      const record = await runBattle({ engine, formatId: entry.format_id ?? config.format_id, seed: entry.seed, teams: { p1: pool.teams[entry.teams.p1] as never, p2: pool.teams[entry.teams.p2] as never }, actors: { p1: firstLegal, p2: firstLegal }, maxTurns: config.generation.max_turns });
      const choices = structuredClone(record.choices);
      yield change({
        plan_index: entry.game,
        seed: record.seed,
        attempt: 1,
        ledger_hash: "0".repeat(64),
        team_indices: { ...entry.teams },
        channels: structuredClone(record.channels),
        team_hashes: { ...record.team_hashes },
        request_hashes: { p1: record.requests.p1.map((r) => r.request_hash), p2: record.requests.p2.map((r) => r.request_hash) },
        choices,
        decisions: [...new Map(choices.map(({ player, request_seq }) => [`${player}:${String(request_seq)}`, { player, request_seq, rows: null, tensor_sha256: digestAt(record.channels[player], request_seq) }])).values()],
        winner: record.winner,
        turns: record.turns,
      });
    }
  };
const files = (at: string): Record<string, string> =>
  Object.fromEntries((readdirSync(at, { recursive: true, encoding: "utf8" }) as string[]).sort().filter((path) => statSync(join(at, path)).isFile()).map((path) => [path, readFileSync(join(at, path), "utf8")]));

/** Plays a generation wholly natively; `elsewhere` writes its games from copies of the tasks, as another thread would get them. */
async function play(name: string, elsewhere: boolean, change: Partial<GenerationOptions> = {}, native: Partial<NativePlay> = {}) {
  const at = join(dir, name);
  mkdirSync(join(at, "episodes"), { recursive: true });
  const tasks: RecordTask[] = [];
  let written: NativeAttemptResult | undefined;
  const used = change.pool ?? pool;
  const record_writer: RecordWriter = async (task) => {
    const whole = { ...task, record: isHeld(task.record) ? task.record.whole() : task.record };
    tasks.push(whole);
    return structuredClone(await writeRecordTask(structuredClone(whole), { engine, known_synthetic: used.known_synthetic, digest }));
  };
  const seam: NativePlay = { route: (plan) => new Set(plan.map(({ game }) => game)), play: backend(), writers: 3, spool: join(at, "spool"), audit: { digest, seat: (side) => side === POLICY }, on_written: (result) => void (written = result), ...(elsewhere ? { record_writer } : {}), ...native };
  const result = await playGeneration({ engine, config, generation: 1, policy_id: POLICY, routed_policy_id: ROUTED, client: { beginGame: () => Promise.resolve(), ask: () => Promise.reject(new Error("no game is played here")) } as never, pool, episodes_dir: join(at, "episodes"), stream_path: join(at, "stream.jsonl"), native: seam, ...change });
  return { result, written, tasks, files: files(at) };
}

describe("a record written elsewhere", () => {
  it("gives the generation the same files, stream, result and audit count", async () => {
    const here = await play("here", false);
    const there = await play("there", true);
    expect(there.tasks).toHaveLength(planGeneration(config, 1, poolShape(pool)).length);
    expect(there.files).toEqual(here.files);
    expect(Object.keys(here.files).some((path) => path.startsWith("spool"))).toBe(true);
    expect(there.result.set).toEqual(here.result.set);
    expect(there.written).toEqual(here.written);
    expect(here.written?.audit.checked).toBeGreaterThan(0);
  }, 300_000);

  it("is told only the game's two teams, and which seats are audited: none of a game the audit leaves out, every seat when the audit names none", async () => {
    const sampled = await play("sampled", true, {}, { audit: { digest, seat: (side) => side === POLICY, game: (game) => game % 2 === 0 } });
    for (const { record, audited, teams, sides } of sampled.tasks) {
      expect(teams).toEqual({ p1: pool.teams[record.team_indices.p1], p2: pool.teams[record.team_indices.p2] });
      expect([...audited]).toEqual(record.plan_index % 2 === 0 ? [sides.p1, sides.p2].filter((side) => side === POLICY) : []);
    }
    expect(sampled.written?.audit.checked).toBe((await play("sampled-here", false, {}, { audit: { digest, seat: (side) => side === POLICY, game: (game) => game % 2 === 0 } })).written?.audit.checked);
    const every = await play("every", true, {}, { audit: { digest } });
    expect(every.tasks.every(({ audited, sides }) => audited.length === 2 && audited[0] === sides.p1 && audited[1] === sides.p2)).toBe(true);
    expect(every.written).toEqual((await play("every-here", false, {}, { audit: { digest } })).written);
  }, 300_000);

  it("gives back the examples' text only while it is wanted; the stream is the same without it", async () => {
    const kept: number[] = [];
    const count = (writer: RecordWriter): RecordWriter => async (task) => {
      const written = await writer(task);
      kept.push(written.spooled.length);
      return written;
    };
    const tools = { engine, known_synthetic: pool.known_synthetic, digest };
    const none = await play("none-kept", true, {}, { spool_memory_chars: 0, record_writer: count((task) => writeRecordTask(task as RecordTask, tools)) });
    expect(kept.every((n) => n === 0)).toBe(true);
    expect(none.files["stream.jsonl"]).toBe((await play("all-kept", false)).files["stream.jsonl"]);
  }, 300_000);

  it("keeps the class of a pool with public teams, and each format's manifest", async () => {
    const from = pool.teams.length - 3;
    const public_teams = { path: "unread", snapshot_hash: "a".repeat(64), share_permille: 500 };
    const mixed: TrainingPool = { ...pool, known_synthetic: new Set(pool.hashes.slice(0, from)) as unknown as TrainingPool["known_synthetic"], private: [{ source: "public", snapshot_hash: public_teams.snapshot_hash, count: 3, share_permille: 500, holdout: [false, false, false] }] };
    const change = { config: { ...config, public_teams }, pool: mixed };
    const there = await play("public-there", true, change);
    expect(there.files).toEqual((await play("public-here", false, change)).files);
    expect(Object.entries(there.files).filter(([path]) => path.startsWith("episodes")).every(([, text]) => (JSON.parse(text) as { data_class: string }).data_class === "private")).toBe(true);
    const regimes = readTrainingRunConfig({ ...tiny, sheet_regimes: { open_format: ACTIVE_OPEN_FORMAT, closed_share_ppm: 500_000, open_only_generations: 1, closed_sheet_source: "revealed-only/1" } });
    expect(new Set(planGeneration(regimes, 2, poolShape(pool)).map((entry) => entry.format_id)).size).toBe(2);
    const both = { config: regimes, generation: 2 };
    const formats = await play("regimes-there", true, both);
    expect(formats.files).toEqual((await play("regimes-here", false, both)).files);
    expect(new Set(formats.tasks.map(({ manifest }) => manifest.format_id)).size).toBe(2);
  }, 300_000);

  it("fails as the play process's own writer does, and leaves nothing of the attempt", async () => {
    const wrongDigest = (record: NativeGameRecord): NativeGameRecord => ({ ...record, decisions: record.decisions.map((decision, at) => (record.plan_index === 1 && at < 2 ? { ...decision, tensor_sha256: "0".repeat(64) } : decision)) });
    const wrongTeam = (record: NativeGameRecord): NativeGameRecord => (record.plan_index === 1 ? { ...record, team_hashes: { ...record.team_hashes, p1: "f".repeat(64) } } : record);
    const noTeam = (record: NativeGameRecord): NativeGameRecord => (record.plan_index === 1 ? { ...record, team_indices: { ...record.team_indices, p2: 1_000_000 } } : record);
    for (const [name, change, type] of [["digest", wrongDigest, NativeAuditError], ["team", wrongTeam, NativeRecordError], ["no-team", noTeam, NativeRecordError]] as const) {
      const said: unknown[] = [];
      for (const elsewhere of [false, true]) {
        said.push(await play(`${name}-${String(elsewhere)}`, elsewhere, {}, { play: backend(change), audit: { digest } }).catch((error: unknown) => error));
        expect(existsSync(join(dir, `${name}-${String(elsewhere)}`, "episodes"))).toBe(false);
        expect(existsSync(join(dir, `${name}-${String(elsewhere)}`, "spool"))).toBe(false);
      }
      for (const error of said) expect(error).toBeInstanceOf(type);
      expect((said[1] as Error).message).toBe((said[0] as Error).message);
      expect((said[1] as NativeAuditError).seen).toEqual((said[0] as NativeAuditError).seen);
    }
  }, 300_000);

  it("works without training examples, and refuses a run that reads opponent sheet blocks and a writer whose feature set is not the attempt's", async () => {
    const there = await play("no-spool", true, {}, { spool: undefined as never });
    expect(there.files["stream.jsonl"]).toBe((await play("no-spool-here", false, {}, { spool: undefined as never })).files["stream.jsonl"]);
    await expect(play("sheet", true, { sheet: {} as never })).rejects.toThrow(/sheet/);
    const [task] = there.tasks as [RecordTask];
    await expect(writeRecordTask({ ...task, attempt: { ...task.attempt, features_dir: join(dir, "rows") } }, { engine, known_synthetic: pool.known_synthetic, digest })).rejects.toThrow("exactly when the run has one");
  }, 300_000);
});
