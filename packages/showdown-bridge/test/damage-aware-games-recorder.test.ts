import { describe, expect, it } from "vitest";
import { loadDamageAwareConfig } from "../src/damage-aware-config.ts";
import { type GameSpec, newRecordedInto, playRecorded, recordedTables, recording, type RecorderContext } from "../src/damage-aware-games.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import type { PokemonSet } from "../src/engine.ts";
import { corpus, engine, mechanics, snapshot, vocabulary } from "./damage-aware-support.ts";

// ADR-032 L4b-2b-ii (#1588): the games recorder the admission script's fresh corpus uses.
const ctx: RecorderContext = { engine, vocabulary, snapshot, config: loadDamageAwareConfig("v3", vocabulary), mechanics };
const battle = corpus[0] as (typeof corpus)[number];
const spec = (opponent: string, pair: string | null): GameSpec => ({
  corpus: "t", battle: "t0", pair, seat: "p1", opponent, seed: battle.seed,
  teams: { p1: battle.teams.p1 as PokemonSet[], p2: battle.teams.p2 as PokemonSet[] }, actor_seeds: battle.actor_seeds,
});

describe("the recorder", () => {
  it("records a game against each kind of opponent, with its decisions, probe answers and verdicts", async () => {
    for (const opponent of ["random-legal", "pending-first", "first-legal"]) {
      const into = newRecordedInto();
      const game = await playRecorded(ctx, into, spec(opponent, opponent === "first-legal" ? "pair" : null), 12);
      expect(game.decisions.length).toBeGreaterThan(0);
      expect(game.opponent).toBe(opponent);
      expect(game.opponent_team === null).toBe(opponent !== "first-legal");
      const tables = recordedTables(ctx, into);
      expect(Object.keys(tables.legality).length).toBeGreaterThan(0);
      expect(Object.keys(tables.probe)).toEqual([...Object.keys(tables.probe)].sort());
    }
  }, 120_000);

  it("finds an own Pokemon without a nickname by its species", async () => {
    const unnamed = (battle.teams.p1 as PokemonSet[]).map((set) => ({ ...structuredClone(set), name: "" }));
    const game = await playRecorded(ctx, newRecordedInto(), { ...spec("random-legal", null), teams: { p1: unnamed, p2: battle.teams.p2 as PokemonSet[] } }, 12);
    expect(game.decisions.length).toBeGreaterThan(0);
  }, 120_000);

  it("records every validateSet call through the engine proxy and passes everything else through", () => {
    const seen = new Map<string, PokemonSet>();
    const asked = recording(engine, seen);
    expect(asked.commit).toBe(engine.commit);
    const validator = asked.sim.TeamValidator.get(GOLDEN_FORMAT) as unknown as { validateSet(set: PokemonSet, options: unknown): unknown; format: unknown; validateTeam: unknown };
    validator.validateSet(structuredClone(battle.teams.p1[0] as PokemonSet), {});
    expect(seen.size).toBe(1);
    expect(validator.format).toBeDefined();
    expect(typeof validator.validateTeam).toBe("function");
    expect(asked.sim.Dex).toBe(engine.sim.Dex);
    expect(typeof (asked.sim.TeamValidator as unknown as { name: unknown }).name).toBe("string");
  });
});
