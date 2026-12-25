// One share of a generation played with the native backend, on a stand-in engine (the pinned Showdown) and with no native module.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type BackendAdmission } from "@areneon/differential";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding, type Standing } from "@areneon/native-engine-bridge";
import { activeFormatSample, actorRule, featureSetup, GOLDEN_FORMAT, loadEngine, NativeAuditError, planGeneration, type PlayedEntry, type PolicyClient, poolShape, readShardFile, readTrainingRunConfig, type ShareManifest, type ShareOrder, showdownBattleBackend, trainingTeamPool, type TrainingPool } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { playNativeGeneration } from "../src/native-generation.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { type NativeShareInput, ownNativeOrder, playNativeShare } from "../src/native-share.ts";
import { checkShare, sameShare, ShareRefusedError } from "../src/share-checks.ts";
import { nativeShareManifest, playEnvironment } from "../src/share-manifest-writer.ts";

const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
const POLICY = `policy:${"c".repeat(64)}`;
const ROUTED = `policy:${"d".repeat(64)}`;
const TEAM = entitiesOf(traceNamed("x"));
const DIGEST = "0".repeat(64);
const pair = { of_generation: 0, battle: "1".repeat(64), preview: "2".repeat(64) };
const code_commit = "3".repeat(40);
const digest = () => Promise.resolve(DIGEST);
let pool: TrainingPool;
let dir: string;
let ledger: BackendAdmission;
beforeAll(() => {
  pool = trainingTeamPool(engine, config.generation.excluded_abilities);
  dir = mkdtempSync(join(tmpdir(), "areneon-native-share-"));
  ledger = ledgerOf([{ count: 60, entities: TEAM }]);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({
  beginGame: () => Promise.resolve(),
  ask(_battle, query) {
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never);
  },
});

/** The pinned Showdown as the native engine. Every decision is recorded with a digest (`wrong`: the games recorded with another one); `differs` drops the first draws of every game; `bare` records no decision. */
const standIn = (change: { differs?: boolean; wrong?: readonly number[]; skip?: readonly number[]; bare?: boolean } = {}): NativeBackend & { asked: { games: number[]; skips_of: number | undefined }[] } => {
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  const natural: BattleBackend = change.differs !== true ? real : { ...real, start: (batch) => real.start(batch).map((r) => (r.ok ? { ...r, result: { ...r.result, output: { ...r.result.output, draws: [] } } } : r)) as never };
  const host = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => natural, forcedBackend: () => real });
  const asked: { games: number[]; skips_of: number | undefined }[] = [];
  return {
    ...host,
    asked,
    async *play(entries, tools, ctx) {
      asked.push({ games: entries.map((entry) => entry.game), skips_of: ctx.skips_of });
      const left = new Set(change.skip);
      for (const { game } of entries.filter((entry) => left.has(entry.game))) yield { plan_index: game, skipped: "reader_capacity" };
      for await (const played of host.play(entries.filter((entry) => !left.has(entry.game)), tools, ctx)) {
        if (!("decisions" in played) || change.bare === true) yield played;
        else {
          const tensor_sha256 = change.wrong?.includes(played.plan_index) === true ? "f".repeat(64) : DIGEST;
          yield { ...played, decisions: played.choices.map((c) => ({ player: c.player, request_seq: c.request_seq, tensor_sha256 })) as never };
        }
      }
    },
  };
};
/** Games 0, 2 and 4 of the six are played natively. */
const even = (plan: readonly { game: number }[], s: Standing) => new Set(s.mode === "native" ? plan.filter((e) => e.game % 2 === 0).map((e) => e.game) : []);
const common = (backend: NativeBackend) => ({
  options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
  routed_policy_id: ROUTED,
  standing: newStanding(ledger),
  backend,
  forms: { forms: [] } as never,
  classes,
  writers: 2,
  route: even,
  entities: () => TEAM,
});
type Change = Partial<Omit<NativeShareInput, "order">> & { order?: Partial<ShareOrder> };
/** The input for one share of a full audit, with an order that agrees with what the machine computes. */
async function input(name: string, shares: number, share: number, backend: NativeBackend = standIn(), change: Change = {}): Promise<NativeShareInput> {
  const base = { ...common(backend), ...(change.options === undefined ? {} : { options: change.options }), attempt: 1, pair, code_commit };
  const { play, ...own } = await ownNativeOrder(base);
  const order = { schema_version: 1, data_class: "synthetic", ...own, shares, play: { kind: "native", backend_commit: play.backend_commit, admission_hash: play.admission_hash, audit: { kind: "full" }, shadow_games: [...play.native_games] }, ...change.order } as ShareOrder;
  return { ...base, share, dir: join(dir, name), audit: { digest }, ...change, order };
}
/** The tiny config with the candidate feature set, its feature configs and a worker that states the set. */
function featured() {
  const withSet = (hash: string) => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...(raw as unknown as { model: { encoder: object } }).model, encoder: { ...(raw as unknown as { model: { encoder: object } }).model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
  let hash = "";
  try {
    featureSetup(engine, withSet("0".repeat(64)));
  } catch (error) {
    hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
  }
  const config = withSet(hash);
  const features = (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs;
  return { config, features, worker: Object.assign(client(), { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } }) };
}

const files = (path: string): string[] => (existsSync(path) ? readdirSync(path).sort() : []);
const native = (order: ShareOrder) => order.play as Extract<ShareOrder["play"], { kind: "native" }>;

describe("one share of a native generation", () => {
  it.each([1, 2, 3])("holds exactly its games with the whole plan's seeds and teams: %i shares together are the generation one unit commits", async (shares) => {
    const out = join(dir, `whole-${shares}`);
    mkdirSync(out);
    const whole = await playNativeGeneration({ ...common(standIn()), out, now: () => 1_800_000_000, audit: { mode: "full", digest } });
    const plan = planGeneration(config, 1, poolShape(pool));
    const rows: PlayedEntry["row"][] = [];
    const episodes: string[] = [];
    let audited = 0;
    const replayed: number[] = [];
    for (let share = 0; share < shares; share++) {
      const ordered = await input(`share-${share}-of-${shares}`, shares, share);
      const played = await playNativeShare(ordered);
      const mine = plan.filter((entry) => entry.game % shares === share);
      expect(played.games).toEqual({ played: mine.map((entry) => entry.game), forfeited: [], skipped: [] });
      const entries = readShardFile(join(ordered.dir, "game-rows.jsonl"));
      expect(entries.map(({ row }) => [row.game, row.seed])).toEqual(mine.map((entry) => [entry.game, entry.seed]));
      for (const name of files(join(ordered.dir, "episodes"))) expect(readFileSync(join(ordered.dir, "episodes", name), "utf8")).toBe(readFileSync(join(out, "episodes", name), "utf8"));
      rows.push(...entries.map(({ row }) => row));
      episodes.push(...files(join(ordered.dir, "episodes")));
      audited += played.audit.checked;
      expect(played.audit).toEqual({ eligible: played.audit.checked, checked: played.audit.checked, mismatched: 0 });
      expect(played.extra_audit).toBeUndefined();
      expect(played.shadow).toMatchObject({ replayed: mine.filter((entry) => entry.game % 2 === 0).map((entry) => entry.game), reference_limit: [], differing: [] });
      replayed.push(...played.shadow.replayed);
    }
    expect(episodes.sort()).toEqual(files(join(out, "episodes")));
    expect(rows.sort((a, b) => a.game - b.game)).toEqual(whole.result.games);
    expect(audited).toBe(whole.summary.tensor_audit.checked);
    expect(replayed).toHaveLength(whole.summary.native.shadow_games);
  }, 300_000);

  it("leaves the native games' training examples and recorded digests for whoever joins the shares", async () => {
    const ordered = await input("left", 3, 1);
    await playNativeShare(ordered);
    expect(files(ordered.dir)).toEqual(["episodes", "game-rows.jsonl", "spool", "tensor-digests.jsonl"]);
    const [entry] = readShardFile(join(ordered.dir, "game-rows.jsonl")).filter(({ game }) => game === 4);
    const own = (entry as PlayedEntry).stored?.filter((ref) => ref.behaviour_policy_id === POLICY).map(({ hash }) => `${hash}.jsonl`);
    expect(files(join(ordered.dir, "spool"))).toEqual(own?.sort());
    const lines = readFileSync(join(ordered.dir, "tensor-digests.jsonl"), "utf8").trimEnd().split("\n").map((line) => JSON.parse(line) as { game: number; decisions: { player: string; request_seq: number; tensor_sha256: string }[] });
    expect(lines.map(({ game }) => game)).toEqual([4]);
    expect(lines[0]?.decisions.length).toBeGreaterThan(0);
    expect(lines[0]?.decisions[0]).toEqual({ player: "p1", request_seq: 1, tensor_sha256: DIGEST });
  }, 300_000);

  it("leaves the play-time rows of a pair that reads candidate features", async () => {
    const { config: own, features, worker } = featured();
    const options = { ...common(standIn()).options, config: own, client: worker, features };
    const ordered = await input("featured", 3, 1, standIn({ bare: true }), { options, audit: { digest, seat: () => false } });
    const played = await playNativeShare(ordered);
    const rows = files(join(ordered.dir, "features"));
    expect(rows.length).toBeGreaterThan(0);
    const episodes = files(join(ordered.dir, "episodes")).map((name) => name.slice(0, 64));
    expect(rows.every((name) => episodes.includes(name.slice(0, 64)))).toBe(true);
    expect(played.audit).toEqual({ eligible: 0, checked: 0, mismatched: 0 });
  }, 300_000);

  it("audits only the seats it is told to", async () => {
    const every = await playNativeShare(await input("every-seat", 1, 0));
    const own = await playNativeShare(await input("own-seats", 1, 0, standIn(), { audit: { digest, seat: (side) => side === POLICY }, sheet_build: () => Promise.reject(new Error("this run has no sheet")) }));
    expect(own.audit.eligible).toBeGreaterThan(0);
    expect(own.audit.eligible).toBeLessThan(every.audit.eligible); // the scripted opponent's seat is not looked at
  }, 300_000);

  it("is a share the checks accept, also with an audit beyond the order", async () => {
    const environment = playEnvironment(JSON.parse(readFileSync(root("fixtures/native-loop/inference-env-in-process.json"), "utf8")));
    const base = (await input("unused", 1, 0)).order;
    const sampled = { play: { ...native(base), audit: { kind: "sampled", stride: 4 } } } as Partial<ShareOrder>;
    const copies = [];
    for (const everything of [false, true]) {
      const ordered = await input(`checked-${String(everything)}`, 2, 0, standIn(), { order: sampled, audit: { digest, everything } });
      const played = await playNativeShare(ordered);
      const manifest = await nativeShareManifest({ order: ordered.order, share: 0, dir: ordered.dir, played, environment });
      copies.push(await checkShare(manifest, { order: ordered.order, own: await ownNativeOrder(ordered), share: 0, environment, dir: ordered.dir }));
    }
    expect(copies[1]?.play).toHaveProperty("extra_audit");
    expect(sameShare(...(copies as [ShareManifest, ShareManifest]))).toBe(true);
  }, 300_000);

  it("writes the same bytes when it is played again", async () => {
    const inputs = [await input("again-a", 2, 0), await input("again-b", 2, 0, standIn(), { writers: 1 })];
    for (const one of inputs) await playNativeShare(one);
    const [a, b] = inputs.map((one) => one.dir) as [string, string];
    const all = (path: string): string[] => (readdirSync(path, { recursive: true }) as string[]).filter((name) => name.includes(".")).sort();
    expect(all(b)).toEqual(all(a));
    for (const name of all(a)) expect(readFileSync(join(b, name), "utf8"), name).toBe(readFileSync(join(a, name), "utf8"));
  }, 300_000);

  it("audits the games the order samples and reports what it compared beyond them apart", async () => {
    const order = (await input("unused", 1, 0)).order;
    const sampled = { play: { ...native(order), audit: { kind: "sampled", stride: 4 } } } as Partial<ShareOrder>;
    const asked = await playNativeShare(await input("sampled", 1, 0, standIn(), { order: sampled }));
    expect(asked.audit.checked).toBeGreaterThan(0);
    expect(asked.audit.checked).toBeLessThan(asked.audit.eligible); // game 2 is native and not sampled
    expect(asked.extra_audit).toBeUndefined();
    const more = await playNativeShare(await input("sampled-more", 1, 0, standIn(), { order: sampled, audit: { digest, everything: true } }));
    expect(more.audit).toEqual(asked.audit);
    expect(more.extra_audit).toEqual({ checked: asked.audit.eligible - asked.audit.checked, mismatched: 0 });
    // A share without a sampled game compares nothing for the order.
    const none = await playNativeShare(await input("sampled-none", 3, 2, standIn(), { order: sampled }));
    expect(none.audit).toMatchObject({ checked: 0, mismatched: 0 });
    expect(none.audit.eligible).toBeGreaterThan(0);
  }, 300_000);

  it("fails whole, with no file left, when the audit finds a difference, also beyond what the order asks for", async () => {
    const order = (await input("unused", 1, 0)).order;
    const sampled = { play: { ...native(order), audit: { kind: "sampled", stride: 4 } } } as Partial<ShareOrder>;
    const wrong = await input("wrong", 1, 0, standIn({ wrong: [2] }));
    await expect(playNativeShare(wrong)).rejects.toThrow(NativeAuditError);
    expect(existsSync(wrong.dir)).toBe(false);
    await expect(playNativeShare(await input("wrong-more", 1, 0, standIn({ wrong: [2] }), { order: sampled, audit: { digest, everything: true } }))).rejects.toThrow(NativeAuditError);
    // Not looked at under the order alone; its recorded digests are left, so the generation's floor can still ask for it.
    expect((await playNativeShare(await input("not-looked-at", 1, 0, standIn({ wrong: [2] }), { order: sampled }))).audit.mismatched).toBe(0);
  }, 300_000);

  it("replays the order's games of its own share only and hands back what differs, with the forced replay's answer; it decides nothing", async () => {
    const differing = await playNativeShare(await input("differs", 3, 1, standIn({ differs: true })));
    expect(differing.shadow).toMatchObject({ replayed: [4], reference_limit: [], differing: [4] });
    expect(differing.shadow.steps).toBeGreaterThan(0);
    expect(differing.shadow_report?.differences.map((d) => [d.battle_id, d.kind])).toEqual([["game-4", "draws"]]);
    expect([...differing.forced]).toEqual([[4, "equal"]]);
  }, 300_000);

  it("holds its skipped games to the cap of the whole generation, and shadows none of them", async () => {
    const backend = standIn({ skip: [4] });
    const played = await playNativeShare(await input("skipped", 3, 1, backend));
    expect(backend.asked).toEqual([{ games: [4], skips_of: 3 }]);
    expect(played.games).toEqual({ played: [1], forfeited: [], skipped: [4] });
    expect(played.shadow).toEqual({ replayed: [], reference_limit: [], differing: [], steps: 0 });
    expect(played.shadow_report).toBeNull();
    const over = await input("skipped-over", 1, 0, standIn({ skip: [0, 4] }));
    await expect(playNativeShare(over)).rejects.toThrow(/more games than the attempt's cap/);
    expect(existsSync(over.dir)).toBe(false);
  }, 300_000);

  it("refuses an order it did not compute itself, a share the order has not, play on Showdown and a directory that is there, before it plays", async () => {
    const backend = standIn();
    const refusal = async (change: Change, share = 0): Promise<unknown> => playNativeShare(await input("refused", 2, share, backend, change)).catch((error: unknown) => (error instanceof ShareRefusedError ? error.rule : (error as Error).message));
    expect(await refusal({ order: { plan_hash: "9".repeat(64) } })).toBe("other-plan");
    expect(await refusal({ order: { code_commit: "9".repeat(40) } })).toBe("other-code");
    const { order } = await input("unused", 2, 0);
    expect(await refusal({ order: { play: { ...native(order), shadow_games: [] } } })).toBe("shadow-sample-too-small");
    expect(await refusal({ order: { play: { kind: "showdown" } } })).toBe("other-backend");
    for (const share of [2, -1, 0.5]) expect(await refusal({}, share)).toBe("the order has no such share");
    mkdirSync(join(dir, "refused"));
    writeFileSync(join(dir, "refused", "kept"), "");
    expect(await refusal({})).toBe("the share's directory is already there");
    expect(files(join(dir, "refused"))).toEqual(["kept"]);
    expect(backend.asked).toEqual([]);
  }, 300_000);
});
