// What a sheet builder keeps across the requests of a game (its reading of the channel, the trapping scenarios it played, the port's blocks) never changes a
// block: every request of the committed corpora of both regimes gives the bytes a fresh builder and port give it, and a channel that is not a continuation is read anew.
import { ACTIVE_FORMAT, checkScenario, createSheetBuilder, goldenTeamVocabulary, jcs, type Json, loadMechanicsConfig, type PokemonSet, resolveFormat, sheetForChannel, type SheetSetup, type SheetRegime } from "@areneon/showdown-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import { loadOpenSheetCorpus } from "../../showdown-bridge/src/open-sheet-corpus.ts";
import { loadRandomCorpus, type RandomBattleFile } from "../../showdown-bridge/src/random-corpus.ts";
import * as scenario from "../../showdown-bridge/src/mechanics-scenario.ts";
import { readerSha256 } from "../../public-state/src/index.ts";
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
    const answering = (level: 0 | 2) => ({ ...informed, trapping: { observed: (informed.trapping?.observed ?? []).map(() => 0 as const), shows: () => (informed.trapping?.observed ?? []).map(() => level) } });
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
