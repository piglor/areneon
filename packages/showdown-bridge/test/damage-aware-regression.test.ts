import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { damageAwareActor } from "../src/damage-aware-actor.ts";
import { loadDamageAwareConfig } from "../src/damage-aware-config.ts";
import { recordBranches, recordRegression, type RegressionRecord } from "../src/damage-aware-regression.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { loadRandomCorpus } from "../src/random-corpus.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import { runBattle } from "../src/runner.ts";
import { engine, snapshot, vocabulary } from "./damage-aware-support.ts";

// ADR-032 L4b (#1588): the recording seam of the damage-aware actor and the regression set the native port is held to.

const FIXTURE = join(import.meta.dirname, `../../../fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/regression.json`);
const BRANCHES = join(import.meta.dirname, `../../../fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/branches.json`);
const config = loadDamageAwareConfig("v3", vocabulary);
const mechanics = loadMechanicsConfig(GOLDEN_FORMAT);
const setup = { engine, vocabulary, config, mechanics, snapshot };

describe("the damage-aware regression record", () => {
  it("is what the actor records now: every game of the committed record replays to the committed bytes", async () => {
    const committed = JSON.parse(readFileSync(FIXTURE, "utf8")) as RegressionRecord;
    // the committed record's recipe (--per-corpus 34 --max-turns 12): 34 games reach the random corpus's one Focus Punch holder, whose
    // speed order the probe cannot queue is the record's only `limit` answer; all the games, not only the first of each corpus
    const fresh = await recordRegression({ ...setup, perCorpus: 34, maxTurns: committed.max_turns });
    expect(fresh.engine_commit).toBe(committed.engine_commit);
    expect(fresh.decisions).toBe(committed.decisions);
    expect(fresh.games).toHaveLength(committed.games.length);
    expect(JSON.parse(JSON.stringify(fresh.games))).toEqual(committed.games);
    // untraced, the same games record no decision
    const plain = await recordRegression({ ...setup, perCorpus: 1, maxTurns: committed.max_turns, trace: false });
    expect(plain.games.map((game) => game.opponent)).toEqual(["random-legal", "pending-first", "damage-aware"]);
    expect(plain.games).toHaveLength(3);
    expect(plain.decisions).toBe(0);
    expect((plain.games[0] as { counts: unknown }).counts).toEqual(committed.games[0]?.counts);
  }, 300_000);

  it("reaches a scored query for every random-target move it offers", () => {
    const committed = JSON.parse(readFileSync(FIXTURE, "utf8")) as RegressionRecord;
    let offered = 0;
    for (const decision of committed.games.flatMap((game) => game.decisions)) {
      if (!decision.scored) continue;
      for (const [slot, moves] of (decision.active ?? []).entries()) {
        for (const [index, move] of moves.entries()) {
          if (move.target !== "randomNormal" || !move.damaging) continue;
          // a move no legal choice plays (disabled by Taunt, Encore or a lock) is not scored
          if (!decision.choices.some((choice) => (choice.split(", ")[slot] ?? "").startsWith(`move ${index + 1}`))) continue;
          offered += 1;
          expect(decision.asks.some((ask) => ask.key.startsWith("d:o") && ask.key.endsWith(`:${move.id}`))).toBe(true);
        }
      }
    }
    expect(offered).toBeGreaterThan(0);
  });

  it("holds scored decisions, probe answers of every kind the scorer meets and its counts", () => {
    const committed = JSON.parse(readFileSync(FIXTURE, "utf8")) as RegressionRecord;
    expect(committed.policy_id).toBe("damage-aware@v3");
    const decisions = committed.games.flatMap((game) => game.decisions);
    expect(decisions.length).toBe(committed.decisions);
    expect(decisions.filter((d) => d.scored).length).toBeGreaterThanOrEqual(150);
    const kinds = new Set(decisions.flatMap((d) => d.asks.map((ask) => `${ask.key[0]}:${ask.reply.k}`)));
    for (const wanted of ["d:computed", "d:unsupported", "s:computed", "s:limit"]) expect(kinds.has(wanted)).toBe(true);
    for (const game of committed.games) expect((game.counts as { decisions: number }).decisions).toBe(game.decisions.length);
  });
});

describe("the branch record", () => {
  it("is what the actor records now, and holds the branches the honest corpora never reach", async () => {
    const committed = JSON.parse(readFileSync(BRANCHES, "utf8")) as RegressionRecord;
    const fresh = await recordBranches({ ...setup, perCorpus: 4, maxTurns: committed.max_turns });
    expect(JSON.parse(JSON.stringify(fresh.games))).toEqual(committed.games);
    const decisions = committed.games.flatMap((game) => game.decisions);
    const asks = decisions.flatMap((d) => d.asks);
    expect(asks.some((ask) => ask.reply.k === "refused")).toBe(true);
    expect(decisions.some((d) => d.flagged)).toBe(true);
    expect(decisions.some((d) => d.foes?.ok === false && d.foes.fail === "assumed_set")).toBe(true);
    expect(decisions.some((d) => d.foes?.ok === false && d.foes.fail === "probe_refusal")).toBe(true);
    expect(asks.some((ask) => ask.key.startsWith("s:") && ask.reply.k === "computed" && (ask.reply.answer as { groups: number[][] }).groups.some((group) => group.length > 1))).toBe(true);
    // every fault changes a count the honest games leave at 0
    const totals = (key: string): number => committed.games.reduce((sum, game) => sum + ((game.counts as Record<string, number>)[key] ?? 0), 0);
    for (const key of ["reader_fallbacks", "assumed_set_fallbacks", "probe_refusals"]) expect(totals(key)).toBeGreaterThan(0);
  }, 300_000);
});

describe("the recording seam", () => {
  it("changes no choice and no count: a traced actor plays exactly as an untraced one", async () => {
    const battle = loadRandomCorpus()[0];
    if (battle === undefined) throw new Error("the random corpus is empty");
    const run = async (trace: boolean) => {
      const seen: string[] = [];
      const actor = damageAwareActor({ ...setup, data_class: "synthetic", ...(trace ? { trace: { decision: (record) => void seen.push(record.choice) } } : {}) });
      const record = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: battle.seed, teams: battle.teams, actors: { p1: actor, p2: randomLegalActor(battle.actor_seeds.p2) }, maxTurns: 8, snapshot });
      return { choices: record.choices.map((c) => c.choice), counts: actor.report().counts, seen };
    };
    const traced = await run(true);
    const plain = await run(false);
    expect(traced.choices).toEqual(plain.choices);
    expect(traced.counts).toEqual(plain.counts);
    // every decision of the seat was recorded
    expect(traced.seen.length).toBe(traced.counts.decisions);
    expect(plain.seen).toHaveLength(0);
  }, 120_000);
});
