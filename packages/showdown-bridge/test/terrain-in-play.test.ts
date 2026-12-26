/* eslint-disable @typescript-eslint/no-explicit-any */
// The terrain a damage query declares, against the one in play in the engine.
//
// One battle is played on the pinned engine with a spy on it, which only this test reads: one terrain replaces another and then ends. The shared
// reader is told of no end of the first one. `probe-damage/4` and `probe-damage-sheet/1` must declare the engine's terrain at every request; the
// older sets and the scripted baseline keep the reading their results were made with, and are held to it here.
import { beforeAll, describe, expect, it } from "vitest";
import { createFeatureMemo, FEATURE_SET, FEATURE_SET_4, FEATURE_SET_SHEET, type FeatureConfigs, type FeatureSetId, terrainIds } from "../src/candidate-features.ts";
import { loadDamageAwareConfig } from "../src/damage-aware-config.ts";
import type { Engine, PokemonSet } from "../src/engine.ts";
import { buildFeatures } from "../src/feature-build.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import type { ParsedMechanicsQuery } from "../src/mechanics-query.ts";
import { playerChannel } from "../src/player-channel.ts";
import { type Actor, type ActorContext, type RequestRecord, runBattle } from "../src/runner.ts";
import { importPaste } from "../src/teams.ts";
import { config, engine, mechanics, newActor, snapshot, vocabulary } from "./damage-aware-support.ts";

type Seat = "p1" | "p2";
const configs: FeatureConfigs = { vocabulary, config, mechanics, snapshot, data_class: "synthetic" };
const set = (species: string, ability: string, moves: readonly string[]): string => `${species}\nAbility: ${ability}\nLevel: 50\nEVs: 32 HP / 32 SpA\nModest Nature\n${moves.map((move) => `- ${move}\n`).join("")}\n`;
const BENCH = [set("Milotic", "Marvel Scale", ["Protect"]), set("Snorlax", "Thick Fat", ["Protect"]), set("Corviknight", "Pressure", ["Protect"]), set("Sylveon", "Pixilate", ["Protect"])];
const TEAMS = {
  // Pincurchin brings Electric Terrain as it enters; Whimsicott sets Grassy Terrain over it.
  p1: [set("Pincurchin", "Electric Surge", ["Protect", "Rising Voltage", "Scald"]), set("Whimsicott", "Prankster", ["Grassy Terrain", "Cotton Guard"]), ...BENCH],
  p2: [set("Torkoal", "White Smoke", ["Protect", "Iron Defense"]), set("Ninetales", "Flash Fire", ["Protect", "Calm Mind"]), ...BENCH],
} as const;
const PLAN: Record<Seat, readonly string[]> = {
  p1: ["team 1234", "move 1, move 1", ...Array.from({ length: 6 }, () => "move 1, move 2")],
  p2: ["team 1234", ...Array.from({ length: 7 }, () => "move 2, move 2")],
};

interface Seen { request: RequestRecord; context: ActorContext; terrain: string | null }

/** Every move request of both seats, with the terrain the engine has in play at that moment. */
async function played(): Promise<Record<Seat, Seen[]>> {
  let stream: any = null;
  const Base = engine.sim.BattleStream as unknown as new () => object;
  class Spy extends Base {
    constructor() {
      super();
      // eslint-disable-next-line @typescript-eslint/no-this-alias
      stream = this;
    }
  }
  const spied: Engine = { ...engine, sim: { ...engine.sim, BattleStream: Spy as never } };
  const seen: Record<Seat, Seen[]> = { p1: [], p2: [] };
  const actor = (seat: Seat): Actor => {
    let at = 0;
    return (request, context) => {
      if (request.phase === "move") seen[seat].push({ request: structuredClone(request), context: { ...(context as ActorContext), channel: [...(context as ActorContext).channel] }, terrain: stream.battle.field.terrain || null });
      return PLAN[seat][at++] ?? (request.legal?.choices[0] as string);
    };
  };
  const teams = { p1: importPaste(engine, TEAMS.p1.join("")), p2: importPaste(engine, TEAMS.p2.join("")) };
  await runBattle({ engine: spied, formatId: GOLDEN_FORMAT, seed: "sodium,00000000000000000000000000000001", teams: teams as never, actors: { p1: actor("p1"), p2: actor("p2") }, maxTurns: 7 });
  return seen;
}

/** The terrains a feature set's damage queries declare at a request. */
function declared({ request, context }: Seen, featureSet: FeatureSetId): (string | null)[] {
  const log: ParsedMechanicsQuery[] = [];
  const probe: FeatureConfigs["probe"] = (at, query) => {
    log.push(query);
    return probeMechanics(at, query);
  };
  const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: context.player, lines: [...context.channel] }, "closed");
  const legal = request.legal as NonNullable<RequestRecord["legal"]>;
  buildFeatures(engine, { ...configs, probe }, channel, context.team as PokemonSet[], [...legal.choices, ...legal.pending].map((choice) => ({ choice, pending: false })), createFeatureMemo(), featureSet);
  return [...new Set(log.flatMap(({ query }) => (query.kind === "damage" ? [query.state.terrain] : [])))];
}

describe("the terrain of a damage query", () => {
  let seen: Record<Seat, Seen[]>;
  beforeAll(async () => {
    seen = await played();
  }, 60_000);

  it("the battle has one terrain, then another over it, then none", () => {
    expect(seen.p1.map(({ terrain }) => terrain)).toEqual(["electricterrain", ...Array.from({ length: 4 }, () => "grassyterrain"), null, null]);
  });

  it.each([FEATURE_SET_4, FEATURE_SET_SHEET] as const)("is the one in play for %s, whatever was replaced before", (featureSet) => {
    for (const [index, one] of seen.p1.entries()) expect(declared(one, featureSet), `request ${index}`).toEqual([one.terrain]);
  });

  it("stays the older reading in probe-damage/1: the first by name of those that began and were not named as ended", () => {
    expect(seen.p1.map((one) => declared(one, FEATURE_SET))).toEqual(seen.p1.map(() => ["electricterrain"]));
  });

  it("stays the older reading in the scripted baseline v3, and with it the choice", () => {
    const v3 = loadDamageAwareConfig("v3", vocabulary);
    const last = seen.p1.at(-1) as Seen;
    const choice = (channel: readonly string[]) => newActor({ config: v3, commit: "v3" })(last.request, { ...last.context, channel });
    // No terrain is in play. Rising Voltage is worth more only on the one it still reads: without that one's first line, Scald is the choice.
    expect(last.terrain).toBeNull();
    expect(choice(last.context.channel)).toBe("move 2 1, move 1");
    expect(choice(last.context.channel.filter((line) => !line.startsWith("|-fieldstart|move: Electric Terrain")))).toBe("move 3 1, move 1");
  });

  it("the ids come from the engine's moves", () => {
    expect(terrainIds(engine, GOLDEN_FORMAT)).toEqual(["electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"]);
    expect(terrainIds(engine, GOLDEN_FORMAT)).toBe(terrainIds(engine, GOLDEN_FORMAT));
  });
});
