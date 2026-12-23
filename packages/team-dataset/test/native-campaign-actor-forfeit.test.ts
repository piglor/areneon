// A pair actor's forfeit while RECORDING a battle (#1684: battle 368427, p2's candidate-feature builder found no legal assumed set).
// The runner ends a forfeit with `>forcewin`, which a trace cannot hold, so the shard keeps the index as an `unplayable` line of the
// word `pair-actor-forfeit`, naming the forfeit; the ledger re-records it and requires the identical forfeit.
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ACTIVE_FORMAT, EnumeratorDefectError, loadEngine, showdownBattleBackend, TraceRecordError } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { freshSpec, loadInteractionClasses, poolHash, traceOf } from "../src/differential-battle.ts";
import { CampaignError, campaignSeed, type CampaignSource, reRecordAll, reRecordUnplayable, type UnplayableBattle, unplayableBattles, unplayableVerifier } from "../src/native-campaign.ts";
import { armPool } from "../src/native-engine-arm-cli.ts";
import { readShard, runShard } from "../src/native-campaign-cli.ts";

const FORMAT = ACTIVE_FORMAT;
const COMMIT = "c".repeat(40);
const FORFEIT = { player: "p2", request_seq: 9, cause: "crash", detail: "no candidate features: assumed_set" } as const;
const engine = loadEngine();
const tmp = (): string => mkdtempSync(join(tmpdir(), "actor-forfeit-"));
const forfeitError = (forfeit: Record<string, unknown> | undefined = FORFEIT): TraceRecordError => new TraceRecordError("a forfeit or another harness command cannot be traced", forfeit as never);

let pool: ReturnType<typeof armPool>;
let source: CampaignSource;
beforeAll(() => {
  pool = armPool(engine);
  source = { fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30 };
}, 120_000);

const real = async (index: number) => ({ trace: await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, index, FORMAT, 30)), ms: 1 });
const ports = (record: (index: number) => Promise<{ trace: Awaited<ReturnType<typeof traceOf>>; ms: number }>) => ({
  record,
  natural: showdownBattleBackend(engine) as never,
  forced: showdownBattleBackend(engine) as never,
  classes: loadInteractionClasses(),
  source,
});
const throwsAt = (bad: number, error: Error) => async (index: number) => {
  if (index === bad) throw error;
  return real(index);
};
const line = (index = 1, forfeit: unknown = FORFEIT): UnplayableBattle => ({ source, index, unplayable: { phase: "record", engine_error: "pair-actor-forfeit", forfeit } as never });

describe("a shard with a battle a pair actor forfeits", () => {
  it("writes an unplayable line naming the forfeit, and goes on", async () => {
    const out = join(tmp(), "s.jsonl");
    expect(await runShard(ports(throwsAt(1, forfeitError())), [0, 1], 3, out)).toBe(3);
    const lines = readFileSync(out, "utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(lines[1]).toEqual(line(1));
    expect(lines[2].index).toBe(2);
    expect(readShard(out)[1]).toEqual(line(1));
  }, 120_000);
  it("is a crash for a forfeit of another cause or detail, and for a trace error without a forfeit (negative control)", async () => {
    const others: Error[] = [
      forfeitError({ ...FORFEIT, cause: "timeout" }),
      forfeitError({ ...FORFEIT, detail: "something else" }),
      forfeitError({ ...FORFEIT, detail: "no candidate features: " }),
      forfeitError({ ...FORFEIT, player: "p3" }),
      new TraceRecordError("a forfeit or another harness command cannot be traced"),
      new Error("a forfeit or another harness command cannot be traced"),
    ];
    for (const error of others) {
      const out = join(tmp(), "s.jsonl");
      await expect(runShard(ports(throwsAt(0, error)), [0, 1], 1, out)).rejects.toThrow("cannot be traced");
    }
  });
  it("reads the line back, and refuses a forfeit-word line without a well-formed forfeit, or a forfeit on the engine word", () => {
    const file = join(tmp(), "g.jsonl");
    const bad: Record<string, unknown> = {
      "no forfeit": { source, index: 1, unplayable: { phase: "record", engine_error: "pair-actor-forfeit" } },
      "an extra forfeit field": line(1, { ...FORFEIT, note: "x" }),
      "a fractional request_seq": line(1, { ...FORFEIT, request_seq: 1.5 }),
      "a forfeit that is not an object": line(1, "p2"),
      "a forfeit on the engine word": { source, index: 1, unplayable: { phase: "record", engine_error: "choices-done-after-request", forfeit: FORFEIT } },
    };
    for (const [name, l] of Object.entries(bad)) {
      writeFileSync(file, `${JSON.stringify(l)}\n`);
      expect(() => readShard(file), name).toThrow(CampaignError);
    }
  });
});

describe("the check of a forfeit claim", () => {
  it("accepts the identical forfeit on re-recording", async () => {
    await expect(reRecordUnplayable(line(), async () => Promise.reject(forfeitError()))).resolves.toBeUndefined();
  });
  it("refuses a mismatched re-recording: another forfeit, the engine error, a battle that records", async () => {
    await expect(reRecordUnplayable(line(), async () => Promise.reject(forfeitError({ ...FORFEIT, request_seq: 8 })))).rejects.toThrow("does not reproduce");
    await expect(reRecordUnplayable(line(), async () => Promise.reject(new Error("Choices are done immediately after a request")))).rejects.toThrow("does not reproduce");
    await expect(reRecordUnplayable(line(0), real)).rejects.toThrow("does not crash");
  }, 120_000);
});

describe("the ledger with an actor-forfeit battle", () => {
  it("holds the index slot and lists the word in the report", async () => {
    const held = await reRecordAll([line(1)], 5, async () => Promise.reject(forfeitError()));
    expect([...held]).toEqual([1]);
    unplayableVerifier(source, held)(line(1));
    expect(unplayableBattles([line(1)], 5)).toEqual([{ index: 1, engine_error: "pair-actor-forfeit" }]);
  });
});

describe("a shard with a battle whose waiting switch our list of choices offers a second time", () => {
  const taken = (choice: string, error = "Can't switch: The Pokémon in slot 4 can only switch in once"): { choice: string; legal: false; error: string } => ({ choice, legal: false, error });
  it("writes an unplayable line, reads it back, and the ledger's re-recording must fail the same way", async () => {
    const out = join(tmp(), "s.jsonl");
    const error = new EnumeratorDefectError([taken("pass, switch 4")]);
    expect(await runShard(ports(throwsAt(0, error)), [0, 1], 2, out)).toBe(2);
    const [first, second] = readShard(out);
    expect(first).toEqual({ source, index: 0, unplayable: { phase: "record", engine_error: "queued-switch-offered" } });
    expect(second?.index).toBe(1);
    await expect(reRecordUnplayable(first as UnplayableBattle, throwsAt(0, error))).resolves.toBeUndefined();
    await expect(reRecordUnplayable(first as UnplayableBattle, throwsAt(0, forfeitError()))).rejects.toThrow("does not reproduce the claim");
    await expect(reRecordUnplayable(first as UnplayableBattle, real)).rejects.toThrow("does not crash");
  }, 120_000);
  it("is a crash for every other refused choice (negative control)", async () => {
    for (const refused of [[taken("switch 4, switch 4")], [taken("pass, switch 4", "Can't switch: You can't switch to a fainted Pokémon")], [taken("pass, switch 4"), taken("move 1, pass", "Can't move")], []]) {
      await expect(runShard(ports(throwsAt(0, new EnumeratorDefectError(refused))), [0, 1], 1, join(tmp(), "s.jsonl"))).rejects.toThrow("enumerated choice");
    }
  });
});
