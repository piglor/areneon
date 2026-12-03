import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { damageAwareActor } from "../src/damage-aware-actor.ts";
import { loadDamageAwareConfig } from "../src/damage-aware-config.ts";
import { recordRegression, type RegressionRecord } from "../src/damage-aware-regression.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { loadRandomCorpus } from "../src/random-corpus.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import { runBattle } from "../src/runner.ts";
import { engine, snapshot, vocabulary } from "./damage-aware-support.ts";

// ADR-032 L4b (#1588): the recording seam of the damage-aware actor and the regression set the native port is held to.

const FIXTURE = join(import.meta.dirname, "../../../fixtures/loop/damage-aware-v3/regression.json");
const config = loadDamageAwareConfig("v3", vocabulary);
const mechanics = loadMechanicsConfig(GOLDEN_FORMAT);
const setup = { engine, vocabulary, config, mechanics, snapshot };

describe("the damage-aware regression record", () => {
  it("is what the actor records now: the first battle of the random-play corpus replays to the committed bytes", async () => {
    const committed = JSON.parse(readFileSync(FIXTURE, "utf8")) as RegressionRecord;
    const fresh = await recordRegression({ ...setup, perCorpus: 1, maxTurns: committed.max_turns });
    // one battle of each corpus, against each kind of opponent in turn
    expect(fresh.games.map((game) => game.opponent)).toEqual(["random-legal", "pending-first", "damage-aware"]);
    expect(fresh.engine_commit).toBe(committed.engine_commit);
    expect(JSON.parse(JSON.stringify(fresh.games[0]))).toEqual(committed.games[0]);
    // untraced, the same games record no decision
    const plain = await recordRegression({ ...setup, perCorpus: 1, maxTurns: committed.max_turns, trace: false });
    expect(plain.games).toHaveLength(3);
    expect(plain.decisions).toBe(0);
    expect((plain.games[0] as { counts: unknown }).counts).toEqual(committed.games[0]?.counts);
  }, 120_000);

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
