import { afterEach, describe, expect, it, vi } from "vitest";
import { candidateFeaturesOutcome } from "../src/candidate-features-outcome.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { createFeatureMemo, type FeatureConfigs } from "../src/candidate-features.ts";
import { jcs, type Json } from "../src/canonical-json.ts";
import type { SimRuleTable } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadMechanicsConfig, withMoveOutcome } from "../src/mechanics-config.ts";
import { clearProbeCaches, keptScenario, probeCaches, restoreScenario, scenarioCacheStats, scenarioFormatId, startScenario } from "../src/mechanics-scenario.ts";
import { loadOutcomeConfig } from "../src/outcome-config.ts";
import { playerChannel } from "../src/player-channel.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import { type Actor, runBattle } from "../src/runner.ts";
import { config, corpus, engine, mechanics, snapshot, vocabulary } from "./damage-aware-support.ts";

// #1453: the probe caches (the resolved scenario format with its rule table, and the kept scenario start of every probe path) never change a
// result. With them off every probe starts its scenario itself; the rows are equal bytes on every request of seeded battles, both orders.

const configs: FeatureConfigs = { vocabulary, config, mechanics: withMoveOutcome(mechanics), outcome: { config: loadOutcomeConfig(GOLDEN_FORMAT) }, snapshot, data_class: "synthetic" };

interface Point {
  channel: string[];
  team: Parameters<typeof candidateFeaturesOutcome>[3];
  candidates: { choice: string; pending: boolean }[];
}

async function points(index: number): Promise<Point[]> {
  const battle = corpus[index] as (typeof corpus)[number];
  const out: Point[] = [];
  const base = randomLegalActor(1000 + index);
  const p1: Actor = (request, context) => {
    if (request.phase === "move" && request.legal !== undefined && context?.team !== undefined) {
      const legal = request.legal;
      out.push({ channel: [...context.channel], team: context.team, candidates: [...legal.choices, ...legal.pending].map((choice) => ({ choice, pending: legal.pending.includes(choice) })) });
    }
    return base(request, context);
  };
  await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: battle.seed, teams: battle.teams, actors: { p1, p2: randomLegalActor(2000 + index) }, maxTurns: 12 });
  return out;
}

const rowsOf = (point: Point): string =>
  jcs(candidateFeaturesOutcome(engine, configs, playerChannel({ schema_version: 1, data_class: "synthetic", player: "p1", lines: point.channel }), point.team, point.candidates, createFeatureMemo()) as unknown as Json);

describe("the probe caches change no row", () => {
  it("gives equal bytes with the caches on (cold, then warm) and off, on seeded battles", async () => {
    const all: Point[] = [];
    for (const index of [0, 3, 5]) all.push(...(await points(index)).filter((_, i) => i % 2 === 0));
    expect(all.length).toBeGreaterThan(8);
    probeCaches.enabled = false;
    const reference = all.map(rowsOf);
    probeCaches.enabled = true;
    clearProbeCaches(engine);
    const before = { ...scenarioCacheStats };
    const cold = all.map(rowsOf);
    const warm = all.map(rowsOf);
    expect(cold).toEqual(reference);
    expect(warm).toEqual(reference);
    // Not vacuous: the second pass reused kept starts and the resolved format.
    expect(scenarioCacheStats.start_reused - before.start_reused).toBeGreaterThan(all.length);
    expect(scenarioCacheStats.format_reused).toBeGreaterThan(before.format_reused);
  }, 600_000);
});

/**
 * A battle as canonical JSON: key order is not part of a battle, and neither is the engine's wall-clock stamp. The engine logs `|t:|<unix
 * seconds>` when a battle starts, so two starts a second apart differ in that one line and nowhere else (the flake this guards against).
 */
const canon = (battle: { toJSON(): object }): string => {
  const state = JSON.parse(JSON.stringify(battle.toJSON())) as { log?: string[] };
  if (state.log !== undefined) state.log = state.log.filter((line) => !line.startsWith("|t:|"));
  return jcs(state as Json);
};

describe("the kept scenario", () => {
  const set = (corpus[0] as (typeof corpus)[number]).teams.p1.slice(0, 2);
  const teams = { p1: set, p2: set };
  const scenarioId = scenarioFormatId(mechanics);

  afterEach(() => vi.useRealTimers());

  it("answers the same battle whatever second each start ran in", () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(1_700_000_000_000);
    const kept = keptScenario(engine, scenarioId, teams);
    vi.setSystemTime(1_700_000_001_000);
    const fresh = startScenario(engine, scenarioId, teams);
    expect(JSON.stringify(kept.toJSON())).not.toBe(JSON.stringify(fresh.toJSON()));
    expect(canon(kept)).toBe(canon(fresh));
  });

  it("builds a battle equal to a fresh start, and every call its own battle", () => {
    const fresh = JSON.stringify(startScenario(engine, scenarioId, teams).toJSON());
    const want = canon(startScenario(engine, scenarioId, teams));
    const a = keptScenario(engine, scenarioId, teams);
    const b = keptScenario(engine, scenarioId, teams);
    expect(a).not.toBe(b);
    expect(canon(a)).toBe(want);
    expect(canon(b)).toBe(want);
    expect(canon(restoreScenario(engine, fresh))).toBe(want);
  });

  it("starts the scenario itself every time with the caches off", () => {
    probeCaches.enabled = false;
    try {
      const before = { ...scenarioCacheStats };
      keptScenario(engine, scenarioId, teams);
      keptScenario(engine, scenarioId, teams);
      expect(scenarioCacheStats).toEqual(before);
    } finally {
      probeCaches.enabled = true;
    }
  });

  it("restores the engine's format lookup after every call, a failed one included", () => {
    const formats = engine.sim.Dex.formats;
    const original = formats.get;
    startScenario(engine, scenarioId, teams);
    expect(formats.get).toBe(original);
    expect(() => restoreScenario(engine, "not json")).toThrow();
    expect(formats.get).toBe(original);
  });

  it("builds the scenario format's rule table once, equal to the engine's own, and no battle changes it", () => {
    const formats = engine.sim.Dex.formats;
    const own = formats.getRuleTable(formats.get(scenarioId));
    const tableOf = (battle: unknown): SimRuleTable => (battle as { ruleTable: SimRuleTable }).ruleTable;
    // Every key with its source, and every plain field (the value rules included).
    const content = (table: SimRuleTable): string => JSON.stringify([[...table], Object.entries(table).map(([key, value]) => [key, value instanceof Map ? [...(value as Map<string, string>)] : value])]);
    clearProbeCaches(engine);
    const first = startScenario(engine, scenarioId, teams);
    expect(content(tableOf(first))).toBe(content(own));
    for (const side of ["p1", "p2"] as const) first.choose(side, "default");
    expect(first.turn).toBe(2);
    const second = startScenario(engine, scenarioId, teams);
    expect(tableOf(second)).toBe(tableOf(first));
    expect(content(tableOf(first))).toBe(content(own));
    // The engine itself keeps no table for a format that repeals rules: that is what the kept one is for.
    const format = formats.get(scenarioId);
    expect(formats.getRuleTable(format)).not.toBe(formats.getRuleTable(format));
  });

  // A kept start names only the base format, so a restored battle has the target format's own rule table: the rules the scenario
  // removes are back. That is the one known difference to a started scenario, and these two tests are why it changes no number.
  describe.each([...new Set([mechanics.format_id, ACTIVE_FORMAT])])("a restored battle of %s has the removed rules back", (formatId) => {
    const own = loadMechanicsConfig(formatId);
    const id = scenarioFormatId(own);
    const removed = own.scenario.removed_rule_keys;
    interface Ruled {
      ruleTable: SimRuleTable;
      field: { pseudoWeather: object };
    }
    const ruled = (battle: unknown): Ruled => battle as Ruled;
    const restored = () => restoreScenario(engine, JSON.stringify(startScenario(engine, id, teams).toJSON()));

    it("exactly those, and none has a handler the engine runs after the start", () => {
      const formats = engine.sim.Dex.formats;
      const back = ruled(restored());
      const started = ruled(startScenario(engine, id, teams));
      expect([...back.ruleTable.keys()].filter((key) => !started.ruleTable.has(key)).sort()).toEqual([...removed].sort());
      expect([...started.ruleTable.keys()].filter((key) => !back.ruleTable.has(key))).toEqual([]);
      expect([...back.ruleTable]).toEqual([...formats.getRuleTable(formats.get(formatId))]);
      // `Battle.start` runs these three and returns at once for a restored battle; the team validator runs `onValidateRule`.
      const atStart = ["onBegin", "onTeamPreview", "onBattleStart", "onValidateRule"];
      for (const key of removed) {
        const rule = formats.get(key) as unknown as Record<string, unknown>;
        expect(rule["exists"], key).toBe(true);
        expect(Object.keys(rule).filter((name) => typeof rule[name] === "function" && !atStart.includes(name)), key).toEqual([]);
      }
      expect(back.field.pseudoWeather).toEqual({});
      expect(started.field.pseudoWeather).toEqual({});
    });

    it("and playing on asks for none of them and gives the started battle's state", () => {
      const back = restored();
      const started = startScenario(engine, id, teams);
      const table = ruled(back).ruleTable;
      const asked = new Set<string>();
      ruled(back).ruleTable = new Proxy(table, {
        get(target, name) {
          if (name === "has" || name === "get") {
            return (key: string) => {
              asked.add(key);
              return target[name](key);
            };
          }
          asked.add(String(name).toLowerCase());
          const value: unknown = Reflect.get(target, name, target);
          return typeof value === "function" ? (value.bind(target) as unknown) : value;
        },
      });
      for (let turn = 0; turn < 3; turn++) for (const battle of [back, started]) for (const side of ["p1", "p2"] as const) battle.choose(side, "default");
      expect(started.turn).toBeGreaterThan(1);
      // The control: the record sees the engine's own questions.
      expect([...asked]).toContain("twisteddimensionmod");
      expect([...asked].filter((key) => removed.includes(key))).toEqual([]);
      ruled(back).ruleTable = table;
      expect(canon(back)).toBe(canon(started));
    });
  });

  it("keeps a bounded number of starts: past the limit the table is emptied and later calls still answer", () => {
    const base = (corpus[0] as (typeof corpus)[number]).teams.p1[0] as { level?: number };
    for (let level = 1; level <= 300; level++) {
      const varied = [{ ...base, level: (level % 100) + 1, nature: level % 2 === 0 ? "Hardy" : "Adamant", name: `n${level}` }] as unknown as typeof set;
      keptScenario(engine, scenarioId, { p1: [...varied, ...varied], p2: set });
    }
    expect(canon(keptScenario(engine, scenarioId, teams))).toBe(canon(startScenario(engine, scenarioId, teams)));
  }, 120_000);
});
