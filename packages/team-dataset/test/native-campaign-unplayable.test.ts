// The referee-unplayable battle of the native campaign (#1539): the pinned engine throws `Choices are done immediately after a request`
// while RECORDING a battle (battle 172218 of the train-v1 campaign: Revival Blessing with a fully fainted bench), so no replay exists.
// The shard keeps the index as an `unplayable` line, the ledger lists it, a verifier re-records it, and nothing counts it as compared.
import { appendFileSync, existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { readInteractionClasses } from "@areneon/differential/battle";
import { NATIVE_BATTLE_FORMAT } from "@areneon/native-engine-bridge";
import { loadEngine, showdownBattleBackend } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { freshSpec, loadInteractionClasses, traceOf } from "../src/differential-battle.ts";
import { armPool, armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { type CampaignBattle, CampaignError, campaignLedger, campaignSeed, type CampaignSource, reRecordAll, reRecordUnplayable, type UnplayableBattle, unplayableBattles, unplayableVerifier } from "../src/native-campaign.ts";
import { PAIR_MIXES } from "../src/native-campaign-pair.ts";
import { poolHash } from "../src/differential-battle.ts";
import { readShard, runCampaign, runShard } from "../src/native-campaign-cli.ts";
import { scripted, UNPLAYABLE_CHOICES, UNPLAYABLE_SEED, UNPLAYABLE_TEAMS } from "./unplayable-case.ts";

const FORMAT = "gen9championsvgc2026regmc";
const ENGINE_ERROR = "Choices are done immediately after a request";
const COMMIT = "c".repeat(40);
const engine = loadEngine();
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const classes = readInteractionClasses(JSON.parse(readFileSync(root("config/differential/battle-interaction-classes.v1.json"), "utf8")));
const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const tmp = (): string => mkdtempSync(join(tmpdir(), "unplayable-"));

let pool: ReturnType<typeof armPool>;
let source: CampaignSource;
beforeAll(() => {
  pool = armPool(engine);
  source = { fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30 };
}, 120_000);

const ports = (over: { record?: (index: number) => Promise<{ trace: Awaited<ReturnType<typeof traceOf>>; ms: number }>; progress?: () => { turn?: number; request_seq?: number } } = {}) => ({
  record: over.record ?? (async (index: number) => ({ trace: await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, index, FORMAT, 30)), ms: 1 })),
  natural: showdownBattleBackend(engine) as never,
  forced: showdownBattleBackend(engine) as never,
  classes: loadInteractionClasses(),
  source,
  ...(over.progress === undefined ? {} : { progress: over.progress }),
});
const crashAt = (bad: number, message = ENGINE_ERROR) => {
  const real = ports().record;
  return async (index: number) => {
    if (index === bad) throw new Error(message);
    return real(index);
  };
};

describe("a shard with a battle the referee cannot play", () => {
  it("writes an unplayable line, not a crash, and goes on with the next battle", async () => {
    const out = join(tmp(), "s.jsonl");
    expect(await runShard(ports({ record: crashAt(1) }), [0, 1], 3, out)).toBe(3);
    const lines = readFileSync(out, "utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(lines[1]).toEqual({ source, index: 1, unplayable: { phase: "record", engine_error: "choices-done-after-request" } });
    expect(lines[0].difference).toBeNull();
    expect(lines[2].index).toBe(2);
  }, 120_000);
  it("takes the turn and request_seq from the trace so far, when there is one", async () => {
    const out = join(tmp(), "s.jsonl");
    await runShard(ports({ record: crashAt(0), progress: () => ({ turn: 4, request_seq: 9 }) }), [0, 1], 1, out);
    expect(readShard(out)[0]).toEqual({ source, index: 0, unplayable: { phase: "record", engine_error: "choices-done-after-request", turn: 4, request_seq: 9 } });
  }, 120_000);
  it("is a crash for any other error, and for the same words that are not the engine's whole message (negative control)", async () => {
    for (const message of ["something else", `${ENGINE_ERROR} (and more)`, `wrapped: ${ENGINE_ERROR}`]) {
      const out = join(tmp(), "s.jsonl");
      await expect(runShard(ports({ record: crashAt(0, message) }), [0, 1], 1, out)).rejects.toThrow(message);
      expect(existsSync(out)).toBe(false);
    }
  });
  it("resumes without recording an unplayable index again", async () => {
    const out = join(tmp(), "s.jsonl");
    await runShard(ports({ record: crashAt(1) }), [0, 1], 3, out);
    const boom = async (): Promise<never> => {
      throw new Error("must not be recorded again");
    };
    expect(await runShard(ports({ record: boom }), [0, 1], 3, out)).toBe(0);
    // A larger --battles keeps every line (N is no part of a line's identity) and records only what is new.
    const seen: number[] = [];
    const real = ports().record;
    expect(await runShard(ports({ record: async (i) => (seen.push(i), real(i)) }), [0, 1], 4, out)).toBe(1);
    expect(seen).toEqual([3]);
  }, 120_000);
  it("reads an unplayable line back, and fails closed on any other shape", () => {
    const dir = tmp();
    const good = { source, index: 3, unplayable: { phase: "record", engine_error: "choices-done-after-request", turn: 2, request_seq: 5 } };
    const bad: Record<string, unknown> = {
      "an unknown phase": { ...good, unplayable: { ...good.unplayable, phase: "replay" } },
      "an unknown engine error": { ...good, unplayable: { ...good.unplayable, engine_error: "other" } },
      "an extra field in the claim": { ...good, unplayable: { ...good.unplayable, note: "x" } },
      "an extra field on the line": { ...good, seed: "s" },
      "a fractional turn": { ...good, unplayable: { ...good.unplayable, turn: 1.5 } },
      "a negative request_seq": { ...good, unplayable: { ...good.unplayable, request_seq: -1 } },
      "an unplayable claim that is not an object": { ...good, unplayable: "record" },
      "a battle that also claims unplayable": { ...good, battle_id: "x", steps: 1 },
    };
    const file = join(dir, "g.jsonl");
    writeFileSync(file, `${JSON.stringify(good)}\n`);
    expect(readShard(file)).toEqual([good]);
    for (const [name, line] of Object.entries(bad)) {
      writeFileSync(file, `${JSON.stringify(line)}\n`);
      expect(() => readShard(file), name).toThrow(CampaignError);
    }
    appendFileSync(file, "");
  });
});

describe("the check of an unplayable claim", () => {
  const line = (index: number): UnplayableBattle => ({ source, index, unplayable: { phase: "record", engine_error: "choices-done-after-request" } });
  const crashes = async (): Promise<never> => {
    throw new Error(ENGINE_ERROR);
  };
  it("re-records the battle and accepts it only if the same engine error comes back", async () => {
    await expect(reRecordUnplayable(line(3), crashes)).resolves.toBeUndefined();
  });
  it("re-records every claim below --battles (and only those), and the verifier needs the source and the re-recording", async () => {
    const seen: number[] = [];
    const held = await reRecordAll([line(1), line(9)], 5, async (i) => (seen.push(i), crashes()));
    expect([...held]).toEqual([1]);
    expect(seen).toEqual([1]);
    const verify = unplayableVerifier(source, held);
    verify(line(1));
    expect(() => verify(line(2))).toThrow("nothing re-recorded");
    expect(() => verify({ ...line(1), source: { ...source, max_turns: 31 } })).toThrow("another corpus");
    expect(unplayableBattles([line(4), line(1), line(9)], 5)).toEqual([{ index: 1, engine_error: "choices-done-after-request" }, { index: 4, engine_error: "choices-done-after-request" }]);
  });
  it("refuses a forged claim: a battle that records, or fails another way", async () => {
    const real = ports().record;
    await expect(reRecordUnplayable(line(0), real)).rejects.toThrow("does not crash");
    await expect(
      reRecordUnplayable(line(0), async () => {
        throw new Error("another error");
      }),
    ).rejects.toThrow("another error");
  }, 120_000);
});

describe("the ledger command with a forged unplayable line", () => {
  it("re-records the battle and refuses a claim whose battle records fine", async () => {
    const fork = { dir: tmp(), commit: "" };
    const { execFileSync } = await import("node:child_process");
    const { mkdirSync } = await import("node:fs");
    const { dirname } = await import("node:path");
    const { AUDIT_FILES } = await import("../src/native-campaign.ts");
    for (const file of Object.values(AUDIT_FILES)) {
      mkdirSync(dirname(join(fork.dir, file)), { recursive: true });
      writeFileSync(join(fork.dir, file), `artifact ${file}`);
    }
    const git = (...args: string[]): string => execFileSync("git", ["-C", fork.dir, "-c", "user.name=t", "-c", "user.email=t@t", ...args], { encoding: "utf8" }).trim();
    git("init", "-q");
    git("add", ".");
    git("commit", "-q", "-m", "x");
    fork.commit = git("rev-parse", "HEAD");
    const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
    const seams = { native: stand as never, regression_limit: 1 };
    const common = ["--fork-commit", fork.commit, "--max-turns", "30"];
    const d = tmp();
    await runCampaign(["shard", ...common, "--shard", "0/1", "--battles", "3", "--out", join(d, "s.jsonl")], ROOT, undefined, seams);
    const lines = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    const claimed = { source: lines[1]?.source, index: 1, unplayable: { phase: "record", engine_error: "choices-done-after-request" } };
    writeFileSync(join(d, "forged.jsonl"), [lines[0], claimed, lines[2]].map((b) => `${JSON.stringify(b)}\n`).join(""));
    const ledger = ["ledger", ...common, "--shards", join(d, "forged.jsonl"), "--battles", "3", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", fork.dir];
    await expect(runCampaign(ledger, ROOT, undefined, seams)).rejects.toThrow("does not crash");
    expect(existsSync(join(d, "l.jsonl"))).toBe(false);
  }, 300_000);
});

describe("the ledger with unplayable battles", () => {
  const fake = (index: number): CampaignBattle => ({
    source: { ...source, fork_commit: COMMIT },
    index,
    battle_id: `fresh/${index}`,
    seed: `sodium,${String(index).padStart(32, "0")}`,
    team_hashes: { p1: "1".repeat(64), p2: "2".repeat(64) },
    steps: 10,
    base: ["species:a", "move:m"],
    exercised: Array.from({ length: 10 }, () => ["move:m", "species:a"]),
    classes: Array.from({ length: 10 }, () => []),
    difference: null,
    ms: { record: 1, natural: 1, forced: 1 },
  });
  const unplayable = (index: number): UnplayableBattle => ({ source, index, unplayable: { phase: "record", engine_error: "choices-done-after-request" } });
  const backend = { kind: "native-battle", backend_format: NATIVE_BATTLE_FORMAT, backend_commit: COMMIT };
  const audits = ["1".repeat(64), "2".repeat(64), "3".repeat(64)];
  const PIN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";
  const input = (fresh: (CampaignBattle | UnplayableBattle)[], battles: number, extra: object = {}) => ({ backend, showdown_commit: PIN, fresh, battles, pool_hash: "9".repeat(64), classes, audits, verify: () => undefined, verifyUnplayable: () => undefined, ...extra });
  const all = (n: number, bad: number[]) => Array.from({ length: n }, (_, i) => (bad.includes(i) ? unplayable(i) : fake(i)));

  it("holds the index's slot, lists it, and never counts it as compared or equal", () => {
    const { ledger, corpus } = campaignLedger(input(all(6, [3]), 6));
    expect(corpus.battles).toBe(5);
    expect(corpus.steps).toBe(50);
    expect(corpus.differences).toEqual([]);
    expect(ledger.corpora[0]).toMatchObject({ kind: "fresh", battles: 5, items: 50, unplayable: [3] });
    // The same bytes whatever order the shards came in, and different bytes for another unplayable set.
    expect(campaignLedger(input([...all(6, [3])].reverse(), 6)).ledger).toEqual(ledger);
    expect(campaignLedger(input(all(6, [4]), 6)).ledger).not.toEqual(ledger);
    // No unplayable battle: today's ledger, with no field.
    expect(campaignLedger(input(all(6, []), 6)).ledger.corpora[0]).not.toHaveProperty("unplayable");
  });
  it("accounts for every index below --battles: a missing one, a duplicate or an extra is refused", () => {
    expect(() => campaignLedger(input(all(6, [3]).filter((b) => b.index !== 2), 6))).toThrow("without a gap");
    expect(() => campaignLedger(input(all(5, [3]), 6))).toThrow("without a gap");
    // Lines past --battles are not read.
    expect(campaignLedger(input(all(8, [3, 7]), 6)).ledger.corpora[0]).toMatchObject({ battles: 5, unplayable: [3] });
  });
  it("refuses an unplayable line nobody re-recorded", () => {
    const { verifyUnplayable: _skip, ...bare } = input(all(6, [3]), 6);
    expect(() => campaignLedger(bare)).toThrow(CampaignError);
    expect(() =>
      campaignLedger(
        input(all(6, [3]), 6, {
          verifyUnplayable: () => {
            throw new CampaignError("battle 3 does not crash");
          },
        }),
      ),
    ).toThrow("battle 3 does not crash");
  });
  it("computes the tier on the compared battles: 20,000 slots with one unplayable are 19,999 battles", () => {
    expect(campaignLedger(input(all(20_000, [5]), 20_000)).ledger.entities.every((e) => !e.admitted)).toBe(true);
    const { ledger: more, native_share_ppm } = campaignLedger(input(all(20_001, [5]), 20_001));
    // The f estimate's denominator is the compared battles too: every one of them is native here.
    expect(native_share_ppm).toBe(1_000_000);
    expect(more.corpora[0]).toMatchObject({ battles: 20_000, unplayable: [5] });
    expect(more.entities.some((e) => e.admitted)).toBe(true);
  }, 240_000);
  it("refuses a campaign of nothing but unplayable battles", () => {
    expect(() => campaignLedger(input(all(2, [0, 1]), 2))).toThrow("no compared battle");
  });
});

// Battle 172218, hand-built (test/unplayable-case.ts): its teams, seed and choices recorded on the pinned engine, with no dataset.
describe("battle 172218 replayed by script on the pinned engine", () => {
  const spec = () => ({ battle_id: "fresh/pending-first/172218", format_id: FORMAT, seed: UNPLAYABLE_SEED, teams: UNPLAYABLE_TEAMS, actors: { p1: scripted(UNPLAYABLE_CHOICES.p1), p2: scripted(UNPLAYABLE_CHOICES.p2) }, max_turns: 100 });
  it("makes the unmodified engine throw exactly the referee's error, while recording", async () => {
    await expect(traceOf(engine, spec())).rejects.toThrow(new RegExp(`^${ENGINE_ERROR}$`));
  }, 120_000);
  it("is an unplayable line in a shard, with the turn and request_seq of the last finished step, and the check re-records it", async () => {
    const seen: { turn?: number; request_seq?: number }[] = [];
    let last: { turn?: number; request_seq?: number } = {};
    const record = async () => {
      last = {};
      const fresh = spec();
      return { trace: await traceOf(engine, fresh, { onProgress: (p) => void (last = p) }), ms: 1 };
    };
    const out = join(tmp(), "s.jsonl");
    await runShard({ ...ports({ record }), progress: () => (seen.push(last), last) }, [0, 1], 1, out);
    expect(readShard(out)).toEqual([{ source, index: 0, unplayable: { phase: "record", engine_error: "choices-done-after-request", turn: 10, request_seq: 16 } }]);
    await expect(reRecordUnplayable(readShard(out)[0] as UnplayableBattle, record)).resolves.toBeUndefined();
  }, 120_000);
});

// The 172218 regression: the real pool, so it runs where AREN_TRAIN_V1_DIR names the dataset (the owner's machine), not in CI.
// The pool is named by AREN_TRAIN_V1_DIR (a verified train-v1 dataset directory); unset, the test is skipped.
const TRAIN = process.env.AREN_TRAIN_V1_DIR ?? "";
describe.skipIf(TRAIN === "" || !existsSync(TRAIN))("battle 172218 of the train-v1 campaign (fork 10f88a12)", () => {
  it("rebuilt through the fresh corpus spec is unplayable: the pinned engine throws while recording it", async () => {
    const fork = "10f88a127830f30d96995f2f7cd431b4658529be";
    const { pool: real } = armPoolDetail(engine, TRAIN);
    const src: CampaignSource = { fork_commit: fork, pool_hash: poolHash(real), format_id: FORMAT, max_turns: 100, actor_mix: undefined as never };
    delete (src as { actor_mix?: unknown }).actor_mix;
    const record = async (index: number) => ({ trace: await traceOf(engine, freshSpec(campaignSeed({ backend_commit: fork }), real, index, FORMAT, 100, PAIR_MIXES)), ms: 1 });
    const out = join(tmp(), "s.jsonl");
    await runShard({ ...ports({ record }), source: src }, [172218, 172219], 172219, out);
    expect(readShard(out)).toEqual([{ source: src, index: 172218, unplayable: { phase: "record", engine_error: "choices-done-after-request" } }]);
  }, 600_000);
});
