// Which damage queries ask for the steps the engine's hit loop runs before the damage (`hit_steps`): every one of `probe-damage/4` and
// `probe-damage-sheet/1`, the question whether an ability blocks a shown status included, and none of any other set.
import { describe, expect, it } from "vitest";
import { battleDocument, openSheetFiles } from "../scripts/native-rows-ref.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { createFeatureMemo, FEATURE_SET, FEATURE_SET_4, FEATURE_SET_SHEET, type FeatureConfigs, type FeatureSetId, featureSetIdentity } from "../src/candidate-features.ts";
import { enumerateCandidates } from "../src/choices.ts";
import type { PokemonSet } from "../src/engine.ts";
import { buildFeatures } from "../src/feature-build.ts";
import type { ParsedMechanicsQuery } from "../src/mechanics-query.ts";
import { playerChannel } from "../src/player-channel.ts";
import { decodeRequest } from "../src/request.ts";
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { config, engine, mechanics, snapshot, stubProbe, vocabulary } from "./damage-aware-support.ts";

type Body = ParsedMechanicsQuery["query"];
type Damage = Extract<Body, { kind: "damage" }>;
const configs = (change: Partial<FeatureConfigs> = {}): FeatureConfigs => ({ vocabulary, config, mechanics, snapshot, data_class: "synthetic", ...change });

/** Every distinct query `set` asks at the first `most` move requests of a committed game's seat; the answers are a stand-in's. */
function queriesOf(file: string, seat: "p1" | "p2", set: FeatureSetId, regime: "closed" | "open" = "closed", most = Infinity): Body[] {
  const document = battleDocument(file);
  const { lines } = document.channels[seat] as { lines: string[] };
  const log: ParsedMechanicsQuery[] = [];
  const memo = createFeatureMemo();
  let requests = 0;
  for (const [index, line] of lines.entries()) {
    if (!line.startsWith("|request|")) continue;
    const request = decodeRequest(line.slice("|request|".length));
    if (request.phase !== "move") continue;
    if (++requests > most) break;
    const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines: lines.slice(0, index + 1) }, regime);
    buildFeatures(engine, configs({ probe: stubProbe({ log }) }), channel, document.teams[seat] as PokemonSet[], enumerateCandidates(withoutTurnChoice(request)).candidates, memo, set);
  }
  return log.map(({ query }) => query);
}
const damage = (queries: Body[]): Damage[] => queries.filter((query) => query.kind === "damage");
/** The question whether the set's ability blocks the shown status: the Pokemon hits itself. */
const isStatusQuestion = (query: Damage): boolean => query.attacker.set === query.defender.set && query.attacker.status === null && query.defender.status !== null;
const without = ({ hit_steps: _, ...query }: Damage): string => JSON.stringify(query);

const games = ["b17", "b28", "b187"].map((id) => `fixtures/showdown/${ACTIVE_FORMAT}/search-fidelity/${id}.json`);

describe("the hit steps of a damage query", () => {
  it.each([
    { set: FEATURE_SET_4 as FeatureSetId, regime: "closed" as const },
    { set: FEATURE_SET_SHEET as FeatureSetId, regime: "closed" as const },
    { set: FEATURE_SET_4 as FeatureSetId, regime: "open" as const },
    { set: FEATURE_SET_SHEET as FeatureSetId, regime: "open" as const },
  ])("are asked by every one of $set in $regime games, the status question included", ({ set, regime }) => {
    const queries = (regime === "closed" ? games : openSheetFiles()).flatMap((file) => (["p1", "p2"] as const).flatMap((seat) => queriesOf(file, seat, set, regime)));
    const asked = damage(queries);
    expect(asked.length).toBeGreaterThan(50);
    for (const query of asked) expect(query.hit_steps).toBe(true);
    for (const query of queries) if (query.kind !== "damage") expect(query).not.toHaveProperty("hit_steps");
    expect(asked.some(isStatusQuestion)).toBe(true);
  }, 120_000);

  it("are the only difference to the queries of probe-damage/1 at the first request, before the battle shows anything a set does not give", () => {
    for (const file of games) {
      for (const seat of ["p1", "p2"] as const) {
        const old = damage(queriesOf(file, seat, FEATURE_SET, "closed", 1));
        const now = damage(queriesOf(file, seat, FEATURE_SET_4, "closed", 1));
        expect(old.length).toBeGreaterThan(0);
        for (const query of old) expect(query).not.toHaveProperty("hit_steps");
        expect(now.map(without)).toEqual(old.map(without));
      }
    }
  });

  it("are named by the identity of the two sets that ask them", () => {
    for (const set of [FEATURE_SET_4, FEATURE_SET_SHEET] as const) expect(featureSetIdentity(engine, configs(), set)).toMatchObject({ shown_state_format: "shown-state/5" });
    for (const set of [FEATURE_SET, "probe-damage/2"] as const) expect(featureSetIdentity(engine, configs(), set)).not.toHaveProperty("shown_state_format");
  });
});
