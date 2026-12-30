// What a sheet builder keeps across the requests of a game (its reading of the channel, the trapping scenarios it played, the port's blocks) never changes a
// block: every request of the committed corpora of both regimes gives the bytes a fresh builder and port give it, and a channel that is not a continuation is read anew.
import { ACTIVE_FORMAT, checkScenario, createSheetBuilder, goldenTeamVocabulary, jcs, type Json, loadMechanicsConfig, type PokemonSet, resolveFormat, sheetForChannel, type SheetSetup, type SheetRegime } from "@areneon/showdown-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import { loadOpenSheetCorpus } from "../../showdown-bridge/src/open-sheet-corpus.ts";
import { loadRandomCorpus, type RandomBattleFile } from "../../showdown-bridge/src/random-corpus.ts";
import * as scenario from "../../showdown-bridge/src/mechanics-scenario.ts";
import { interpretChannel, type PublicMon, type PublicState, readerSha256 } from "../../public-state/src/index.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { engine } from "./support.ts";

vi.mock("../../showdown-bridge/src/mechanics-scenario.ts", { spy: true });
afterEach(() => void vi.mocked(scenario.startScenario).mockClear());

const vocabulary = goldenTeamVocabulary();
const scenario_id = checkScenario(engine, loadMechanicsConfig(ACTIVE_FORMAT));
const fresh = (): SheetSetup => ({ engine, vocabulary, port: createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest }), scenario_id });

type Input = Parameters<typeof sheetForChannel>[1];
/** The inputs of every request of one seat, in order. */
function inputs(battle: RandomBattleFile, player: "p1" | "p2"): Input[] {
  const { lines } = battle.channels[player];
  const team = battle.teams[player] as unknown as PokemonSet[];
  return lines.flatMap((line, i) => (line.startsWith("|request|") && !line.startsWith("|request|null") ? [{ player, lines: lines.slice(0, i + 1), team }] : []));
}
const text = (setup: SheetSetup, regime: SheetRegime, input: Input): string => jcs(sheetForChannel(createSheetBuilder(setup, regime), input) as unknown as Json);

describe.each([["closed", loadRandomCorpus().slice(0, 3)], ["open", loadOpenSheetCorpus().slice(0, 4)]] as const)("one builder and one port over a %s game", (regime, battles) => {
  it("give each request the bytes a fresh builder and port give it, and play fewer scenarios", () => {
    const shared = fresh();
    let requests = 0;
    let kept = 0;
    let anew = 0;
    for (const battle of battles) for (const player of ["p1", "p2"] as const) {
      const builder = createSheetBuilder(shared, regime);
      const list = inputs(battle, player);
      const before = vi.mocked(scenario.startScenario).mock.calls.length;
      const found = list.map((input) => jcs(sheetForChannel(builder, input) as unknown as Json));
      const between = vi.mocked(scenario.startScenario).mock.calls.length;
      expect(found, `${battle.id} ${player}`).toEqual(list.map((input) => text(fresh(), regime, input)));
      kept += between - before;
      anew += vi.mocked(scenario.startScenario).mock.calls.length - between;
      requests += list.length;
    }
    expect(requests).toBeGreaterThan(40);
    expect(kept).toBeGreaterThan(0);
    expect(kept).toBeLessThan(anew);
  }, 600_000);
});

describe("a builder given another channel than the one it was reading", () => {
  const [battle] = loadRandomCorpus() as [RandomBattleFile];
  const own = inputs(battle, "p1");
  const late = own[own.length - 1] as Input;

  it("reads it from the start: an earlier request, the other seat, a changed line", () => {
    const setup = fresh();
    const builder = createSheetBuilder(setup);
    const ask = (input: Input): string => jcs(sheetForChannel(builder, input) as unknown as Json);
    const whole = ask(late);
    expect(ask(own[1] as Input)).toBe(text(fresh(), "closed", own[1] as Input));
    const [other] = inputs(battle, "p2") as [Input];
    expect(ask(other)).toBe(text(fresh(), "closed", other));
    expect(ask(late)).toBe(whole);
    // the same length and the same last line, one earlier line another
    const at = late.lines.findIndex((line) => line.startsWith("|move|p2"));
    const changed = { ...late, lines: late.lines.map((line, i) => (i === at ? "|zzunknownline|x" : line)) };
    expect(ask(changed)).toBe(text(fresh(), "closed", changed));
    expect(ask(changed)).not.toBe(whole);
    expect(() => ask({ ...late, lines: late.lines.slice(0, -1) })).toThrow("does not end in a request");
  }, 300_000);
});

describe("one port shared by every committed game, open and closed in turn", () => {
  it("gives every request of every game the block a port that has seen nothing gives it", () => {
    const shared = fresh();
    const [closed, open] = [loadRandomCorpus(), loadOpenSheetCorpus()];
    let requests = 0;
    for (let i = 0; i < Math.max(closed.length, open.length); i++) {
      for (const [regime, battle] of [["closed", closed[i]], ["open", open[i]]] as const) {
        if (battle === undefined) continue;
        for (const player of ["p1", "p2"] as const) {
          const builder = createSheetBuilder(shared, regime);
          for (const input of inputs(battle, player)) {
            // The reference reuses nothing: another port, and another builder for every request.
            expect(jcs(sheetForChannel(builder, input) as unknown as Json), `${battle.id} ${player} line ${input.lines.length}`).toBe(text(fresh(), regime, input));
            requests++;
          }
        }
      }
    }
    expect(requests).toBeGreaterThan(1000);
  }, 1_800_000);
});

describe("a kept block and a foe that left or entered the field", () => {
  // The same evidence about every Pokemon, the same observation and the same answers; only which foes stand on the field differs. A foe that can trap and does
  // not is excluded while it is in play, and nothing is learned of one on the bench: the two blocks differ, whichever is built first.
  type Ask = Parameters<ReturnType<typeof fresh>["port"]["sheet"]>[0];
  const battle = loadRandomCorpus()[0] as RandomBattleFile;
  const [preview] = inputs(battle, "p1") as [Input];
  const { opponent } = interpretChannel("p1", preview.lines).frames.at(-1)?.state as PublicState;
  const holder = vocabulary.roster.find((entry) => entry.abilities.length > 1 && opponent.roster.some((mon) => mon.species === entry.id)) as (typeof vocabulary.roster)[number];
  const ask = (change: Partial<PublicMon>): Ask => ({
    flags: [],
    opponent: { ...opponent, set_facts: "held-facts/2", roster: opponent.roster.map((mon) => (mon.species === holder.id ? { ...mon, ...change } : mon)) },
    trapping: { observed: [0], shows: ({ ability }) => [ability === holder.abilities[0] ? 2 : 0], replay: () => 0 },
  });
  const built = (input: Ask, port = fresh().port): string => JSON.stringify(port.sheet(input));

  it.each<[string, Partial<PublicMon>, Partial<PublicMon>]>([
    ["in play or back on the bench", { active_slot: "a", brought: true }, { active_slot: null, brought: true }],
    ["living or fainted", { active_slot: "a" }, { active_slot: "a", fainted: true }],
    ["with its own ability or one it received", { active_slot: "a" }, { active_slot: "a", ability_received: true }],
    ["with its ability or with none", { active_slot: "a" }, { active_slot: "a", ability_suppressed: true }],
  ])("%s: each order gives the blocks a fresh port gives", (_name, one, other) => {
    const [a, b] = [ask(one), ask(other)];
    expect(built(a)).not.toBe(built(b));
    for (const order of [[a, b, a], [b, a, b]]) {
      const { port } = fresh();
      for (const input of order) expect(built(input, port)).toBe(built(input));
    }
  }, 300_000);
});

describe("a kept block and a trapping check that answers otherwise", () => {
  it("is not used: the block of the new answers is built", () => {
    // Two checks that observe the same and answer differently about the candidates the belief asks for.
    const { port } = fresh();
    const battle = loadRandomCorpus()[0] as RandomBattleFile;
    const seen: Parameters<typeof port.sheet>[0][] = [];
    const spying = { ...fresh(), port: { ...port, sheet: (input: Parameters<typeof port.sheet>[0]) => (seen.push(input), port.sheet(input)) } };
    const builder = createSheetBuilder(spying);
    for (const input of inputs(battle, "p1")) sheetForChannel(builder, input);
    const informed = seen.find((input) => (input.trapping?.observed.length ?? 0) > 0) as (typeof seen)[number];
    const answering = (level: 0 | 2) => ({ ...informed, trapping: { replay: () => 0, observed: (informed.trapping?.observed ?? []).map(() => 0 as const), shows: () => (informed.trapping?.observed ?? []).map(() => level) } });
    const alone = (level: 0 | 2): string => {
      try {
        return JSON.stringify(fresh().port.sheet(answering(level)));
      } catch (error) {
        return String(error);
      }
    };
    expect(alone(2)).not.toBe(alone(0));
    const one = fresh().port;
    for (const level of [0, 2, 0, 2] as const) expect(JSON.stringify(one.sheet(answering(level)))).toBe(alone(level));
  }, 300_000);
});
