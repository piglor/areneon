import { beforeAll, describe, expect, it } from "vitest";
import type { Engine, PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadEngine, probeOutcomeVariant } from "../src/index.ts";
import { loadMechanicsConfig, type MechanicsConfig, withMoveOutcome } from "../src/mechanics-config.ts";
import { historyVariants } from "../src/mechanics-history.ts";
import { type MechanicsContext, MechanicsProbeError, probeMechanics } from "../src/mechanics-probe.ts";
import { readMechanicsQuery } from "../src/mechanics-query.ts";
import { exportPaste, importPaste } from "../src/teams.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { teamFixtures } from "../src/team-fixtures.ts";

const teamFx = teamFixtures(ACTIVE_FORMAT);

// `probeOutcomeVariant`: one `move_outcome` answer of the pinned probe under one resolved history, the per-case answer the native
// layer's fixtures state. With a single variant it is the answer `probeMechanics` gives the whole query.

let engine: Engine;
let config: MechanicsConfig;
let context: MechanicsContext;
beforeAll(() => {
  engine = loadEngine();
  config = withMoveOutcome(loadMechanicsConfig(GOLDEN_FORMAT));
  context = { engine, config };
});

const setOf = (file: string, index: number): string => exportPaste(engine, [importPaste(engine, teamFx.paste(file))[index] as PokemonSet]);
const ZERO = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const NO_CONDITIONS = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
const FIELD = { weather: null, terrain: null, trick_room: false, sides: [NO_CONDITIONS, NO_CONDITIONS] };
const combatant = (set: string, history?: unknown) => ({ set, boosts: ZERO, status: null, hp: null, mega: false, ...(history === undefined ? {} : { history }) });
const move = (side: number, id: string) => ({ side, position: 0, move: id, mega: false });
const outcomeQuery = (ownHistory?: unknown) =>
  readMechanicsQuery({
    schema_version: 1,
    data_class: "synthetic",
    format_id: GOLDEN_FORMAT,
    query: { kind: "move_outcome", sides: [[combatant(setOf("legal-synthetic.txt", 0), ownHistory)], [combatant(setOf("legal-opponent.txt", 0))]], actions: [move(0, "protect"), move(1, "tackle")], asked: 0, target: { side: 0, position: 0 }, state: FIELD },
  });

describe("probeOutcomeVariant", () => {
  it("is the probe's answer when the query has one variant: no history, and a known stall counter", () => {
    for (const history of [undefined, { stall_counter: { kind: "known", value: 3 } }]) {
      const query = outcomeQuery(history);
      const variants = historyVariants(query.query);
      expect(variants).toHaveLength(1);
      const { result } = probeMechanics(context, query);
      if (result.kind !== "computed") throw new Error(`not computed: ${JSON.stringify(result)}`);
      expect(probeOutcomeVariant(context, query, variants[0] ?? null)).toEqual({ kind: "computed", answer: result.answer });
    }
  });

  it("answers a Protect after three successful uses differently from a first Protect: the resolved stall counter is written", () => {
    const first = probeOutcomeVariant(context, outcomeQuery(), null);
    const query = outcomeQuery({ stall_counter: { kind: "known", value: 3 } });
    expect(probeOutcomeVariant(context, query, historyVariants(query.query)[0] ?? null)).not.toEqual(first);
  });

  it("refuses a query that is not a move outcome", () => {
    const stats = readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query: { kind: "stats", set: setOf("legal-synthetic.txt", 0) } });
    expect(() => probeOutcomeVariant(context, stats, null)).toThrow(new MechanicsProbeError("not a move outcome query"));
  });

  it("refuses a query its envelope already answers", () => {
    const refused = readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query: { kind: "stats", set: "Level: 50" } });
    expect(() => probeOutcomeVariant(context, refused, null)).toThrow(new MechanicsProbeError("the envelope answers this query"));
  });
});
